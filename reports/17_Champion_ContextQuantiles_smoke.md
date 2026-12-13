# GLM Champion + CQ12 — bàn giao notebook (29/11/2026)

Notebook duy nhất bàn giao:
`notebooks/17_GLM_Champion_ContextQuantiles_OOF_Holdout.ipynb`.

Đây là ứng viên mới để kiểm chứng trên Kaggle, **chưa có bằng chứng cải thiện Public
0,95219**. Không sử dụng metric mẫu nhỏ hoặc surrogate để chọn ứng viên thắng.

## Thay đổi và cơ sở

Giữ đúng ba source gốc trong Champion_final: GM7_Hier, D03/EDA13/Spline và Stage-D.
Giữ sáu nhánh, weights 24/24/14/20/2/16, locked EDA13, Ext36 và hyperparameters.
Không thay bằng Review v2.

Một thay đổi là thêm 12 conditional empirical-CDF feature vào hai nhánh
Offset-XGB/Offset-CatBoost dùng Ext36. Sáu context: amount/merchant,
velocity/merchant, merchant risk/auth, velocity/auth, txn_count/card,
age/billing mismatch. Mỗi context có logit phân vị nội nhóm và độ lệch so global;
shrink n/(n+50), clip 6/3. Fit chỉ trên training features, không dùng nhãn hay query
để học phân phối; category mới fallback về global và delta 0.

EDA GLM gợi ý lỗi tập trung ở fraud ít cờ; hai tương tác txn_count/card và age/billing
đã có tín hiệu proxy. Chúng cũng đã có trong Champion. CQ12 kiểm tra một biểu diễn
khác cho các mô hình cây nông; không tuyên bố tạo thông tin mới hoặc đã chứng minh tăng AUC.

## FULL trên Kaggle

1. Gắn input cuộc thi `playground-series-s6e11` (train/test/sample CSV), chọn GPU và Internet ON.
2. Import notebook 17, giữ MODE=AUTO, Run All. Không cần dataset chứa mã hoặc cache riêng.
3. Protocol tự chạy outer OOF 3 folds seed 2027; từng outer train dựng lại L1 5 folds
   với original inner-offset 3, không tái dùng global OOF để tạo dự đoán outer validation.
4. Chạy fit riêng trên split holdout 15% seed 9173. Nhãn query không đi vào fitting/early stop.
   Holdout dùng lại bộ nhãn và EDA lịch sử, nên là stability check, không phải xác nhận độc lập mới.
5. Sau đánh giá, L1 Confirm10 và L2 full refit dùng tất cả 699.960 train, gồm các hàng từng
   là holdout; dự đoán đúng 299.984 ID test. Không biến dự đoán full-refit/test thành OOF.

Cổng đã đăng ký trước: complete OOF, delta pooled >=30 ppm, macro >=20 ppm,
3/3 folds dương, delta LogLoss <=2e-5, AP giảm <=5e-4; holdout delta AUC >=0 với
cùng guardrail LL/AP. Không học weights hoặc sweep thêm phương án.

Output tại `/kaggle/working/champion_cq12/`:

- `submission_candidate_cq12_full_refit.csv`: CQ12 cố định, lưu riêng để chủ dự án thử.
- `submission_champion_reproduced_full_refit.csv`: đối chứng train lại từ source Champion.
- `submission.csv`: theo cổng đã khóa; fallback control nếu CQ12 không đạt.
- `oof_predictions.csv`, `holdout_predictions.csv`, `metrics_by_fold.csv`,
  `error_group_deltas.csv`, `fold_assignment.csv`, `experiment_summary.json`, `run_manifest.json`.
- `champion_cq12_results.zip`: gửi lại để phân tích. Giữ toàn bộ `runs/` nếu cần resume.

Tùy chọn gắn CSV Champion lịch sử và điền HISTORICAL_CHAMPION_PATH. Chỉ sau khi kiểm tra
SHA/ID/range, nếu cổng từ chối CQ12, notebook có thể dùng CSV đó làm fallback.
Khi thứ tự sample khớp, fallback sao chép nguyên byte. Khi cần đổi thứ tự, báo rõ
aligned reserialization và giữ SHA nguồn riêng. A/B là mốc test-only riêng nếu gắn
gm_test.csv và v51_refit_test.csv, không được dùng để tạo OOF hoặc tính AUC thiếu nhãn.

## Checkpoint và chi phí

Chưa đo thời gian FULL/GPU memory. Budget 9 giờ là **mềm**, kiểm tra trước một lời gọi
L1 toàn bộ 5/10 folds và giữa nhánh L2. Không ngắt fit đang chạy; một lời gọi L1 có thể
vượt budget nhiều giờ. Source gốc lưu checkpoint theo fold. Khả năng cứu output sau
Kaggle hard termination chưa kiểm tra, không bảo đảm.

Muốn resume phiên mới, gắn toàn bộ output đã lưu và đặt RESUME_OUTPUT_DIR trỏ tới
`champion_cq12` chứa `runs/`. Chỉ dùng cache có cùng dữ liệu, nhãn, ID/order, code,
model settings và môi trường. Runtime được hash từ chính chuỗi source thực thi;
khóa outer results còn chứa live CQ/defaults/weights. Tránh ghép folds từ hai cấu hình.
Mỗi attempt archive các output công bố cũ, giữ checkpoints. OOF chưa đủ không tạo
submission được chọn; không đóng gói failure/budget status cũ như kết quả hiện tại.

## Kiểm chứng thực tế

- Chạy từ đầu trong process CPU mới qua `notebooks/run_smoke.py`, hard timeout 300 giây.
  Final run: exit 0; runner 1,637 giây, parent recorder 1,721 giây.
- 4096 train fixture, 512 test; hai outer folds, một seed 42; 4096 OOF ID và 820 holdout ID.
- CQ12 thật được fit/transform; toàn bộ orchestration, metric, checkpoint, selection guard,
  CSV export và hai mốc A/B được chạy. Các nhánh mô hình là **NumPy surrogate kỹ thuật**;
  không phải EBM/RealMLP/XGB/CAT/LGB của Champion. Selection_performed=false,
  model_training_verified=false; không đánh giá mô hình thắng từ số đo này.
- Đọc lại 7 CSV test: mỗi file 512 ID đầy đủ/duy nhất/đúng sample order, hai cột id/is_fraud,
  xác suất hữu hạn [0,1]. OOF/holdout ID và nhãn khớp fixture; source prediction đúng vai trò.
  Công thức B logit80/20 khớp tới 2e-15; A/B giữ riêng.
- 15/15 unittest PASS. Có golden test CDF ties/unknown category, target independence,
  AUC ties bằng đếm cặp, OOF/holdout boundary, gate, cache identity/resume, stale output,
  budget handler, byte-preserving fallback và authoritative-source fingerprint.
- Bind 10 lời gọi train/build với chữ ký AST của source Champion gốc — PASS. Đây là kiểm tra
  hợp đồng gọi hàm, không phải chạy thuật toán thật.
- Reviewer chỉ đọc mã xác nhận parity source/hyperparameters/weights/logit scale và
  outer label separation. Ba P2 về attempt artifacts, fallback bytes và fingerprint đã có
  test RED trước sửa, rồi GREEN trong suite 15/15. P3 về budget đã bổ sung hướng dẫn.
- Notebook giữ output SMOKE trong 6 code cells và metadata ghi rõ surrogate. Cấu trúc JSON,
  cell IDs, code compile và payload source đã được kiểm tra thủ công bằng script.
  nbformat và Matplotlib không có local: chưa render/kiểm tra trực quan biểu đồ; cell vẽ
  sẽ dùng Matplotlib nếu có trên Kaggle. Không khẳng định visual QA hoặc training FULL đã pass.

Các lệnh tái lập từ project root, dùng Python bundled đã xác định trong lượt 16:

```powershell
python outputs/17_champion_context_quantiles/test_experiment.py
python outputs/17_champion_context_quantiles/record_smoke_notebook.py
python outputs/17_champion_context_quantiles/verify_handoff.py
```

Recorder gọi thật `python notebooks/run_smoke.py notebooks/17_GLM_Champion_ContextQuantiles_OOF_Holdout.ipynb`
trong process mới và chỉ ghi lại stdout theo cell. Không sửa source khi lưu execution outputs.

Chi tiết ở `outputs/17_champion_context_quantiles/smoke_execution_record.json`,
`smoke_csv_verification.json`, `smoke_fresh_process_stdout.txt` và test/runtime authoring sources.
Input Champion CSV gốc vẫn SHA-256 `ee4d6807551f0567a609157282434bfedbdcfe60219070adf0fba419d11ebb14`.
Notebook cuối SHA-256 `867b177741033a78de8402da175907090f3850bc9264ee8d0bb2cc7f8a0d9d43`.

Không cài thuật toán ở local, không chạy reference training, không gọi Kaggle CLI/API/browser,
không push kernel hoặc submit. Cần chủ dự án chạy FULL để xác nhận dependency/GPU, runtime,
OOF/holdout thật và Public LB.
