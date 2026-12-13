# NB19 FULL — kiểm tra ZIP và quyết định sau Public 0,95236

Ngày nhận kết quả: 30/11/2026. Người dùng xác nhận đã submit candidate NB19 và nhận Public **0,95236**, so với Experimental gốc **0,95237**. Quyết định: **chưa thay bản Experimental gốc; kết thúc phép thử penalty 320 ở cấu hình này**. Đây là kết quả chưa đủ thuyết phục, không phải phát hiện lỗi CSV.

## Input và phạm vi kiểm tra

Trong `outputs_kaggle/` hiện có một file: `results_h19.zip`, 216.953.490 byte, 98 members, tổng kích thước giải nén 306.508.117 byte. SHA-256:

`7a3ec9d88feacd5702c4ad33db3c420359c9f4998ca6b9adbd6b7aa22f7e9a54`.

Đã đọc và kiểm CRC/hash của toàn bộ members; tính lại metric từ vector OOF; đối chiếu ID/nhãn với `data/train.csv`, test với sample chính thức, hash cả ba CSV dữ liệu với manifest. Chỉ phân tích artifact có sẵn, **không fit mô hình, không chạy notebook FULL local, không thực thi source lấy từ ZIP, không truy cập Kaggle**.

## NB19 thật sự thay đổi gì

Giữ sáu nhánh chung và weights 24/24/14/20/2/16; chỉ đổi penalty của smoother Bernoulli offset từ 160 sang 320, vẫn dùng 108 cột và trọng số correction 0,24. Cache cho thấy:

`candidate_logit - control_logit = 0.24 * (correction320 - correction160)`.

Đã đối chiếu công thức trên toàn bộ OOF/test, từng nhánh với common_branches, cùng columns/means/scales/auth_levels giữa hai smoother. Penalty mạnh hơn giảm chuẩn hệ số và độ phân tán correction, nhưng thay đổi thứ hạng rất nhỏ: Spearman candidate/control trên test = 0,9999991800; trong top 3.000 chỉ thay hai ID. Đây là mô tả thay đổi, không phải bằng chứng tăng AUC test.

## OOF tính lại độc lập

699.960 dòng, 11.689 fraud, coverage 100%; ba outer folds, mỗi fold 233.320 dòng. ID/nhãn/fold khớp artifact; assignment khớp Outer3 đã dùng ở NB17. Tính AUC bằng rank-sum độc lập với cách tính trong runtime; sai khác metric báo cáo tối đa 1,11e−16.

| Metric | Control penalty 160 cùng lượt | Candidate penalty 320 |
|---|---:|---:|
| Pooled ROC-AUC | 0,950874787600 | 0,950877025580 |
| LogLoss | 0,044088765364 | 0,044088137213 |
| Average precision | 0,533926132381 | 0,533933554055 |
| Brier | 0,010691035077 | 0,010690937701 |

Một ppm AUC = 0,000001. Pooled tăng **2,237980 ppm**, macro tăng **1,982007 ppm**.

| Fold | Control AUC | Candidate AUC | Delta ppm |
|---|---:|---:|---:|
| 0 | 0,952539615146 | 0,952545856784 | +6,241638 |
| 1 | 0,950282076608 | 0,950280743030 | −1,333578 |
| 2 | 0,949822725325 | 0,949823763285 | +1,037960 |

Gate đăng ký giữ nguyên: pooled ≥15 ppm và macro ≥10 ppm **đều không đạt**. Điều kiện coverage, ≥2 fold dương, worst fold ≥−25 ppm, LogLoss/AP đạt. Tái tạo đúng quyết định notebook **INCONCLUSIVE**; không hạ gate sau khi nhìn kết quả.

Khoảng tin cậy paired xấp xỉ 95% cho delta: **[−0,733773; +5,209734] ppm**. Khoảng này chỉ có điều kiện trên các prediction đã fit; không bao trùm bất định train lại/chọn mô hình, không dự báo Private. Không có holdout mới độc lập. Các hạn chế đã biết của phương pháp tái lập, meta-CV nội bộ và feature đã chọn từ các lượt trước vẫn còn; audit ID/scope không chứng minh pipeline hoàn toàn không có selection bias. Chưa có OOF gốc tương ứng để so trực tiếp với A/B lịch sử hoặc CSV Experimental của người bạn.

## Bốn submission và Public

Cả bốn CSV: 299.984 ID duy nhất, đúng tập/thứ tự sample, đúng hai cột `id,is_fraud`, prediction hữu hạn trong [0,1].

| File trong ZIP | Vai trò | SHA-256 | Public người dùng cung cấp |
|---|---|---|---|
| submission.csv | Experimental gốc, không phải candidate | ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe | 0,95237 |
| submission_original_experimental_095237.csv | Trùng byte submission.csv | ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe | Cùng file gốc |
| submission_control_reproduced.csv | Phương pháp penalty160 train lại | 1ba22d37c0549431edcdc0d656de51ede9e1307bd3cf6d5d94fa50f30a4cf88c | Chưa có |
| submission_candidate_smooth_l2_320.csv | Penalty320 mới | de03e6377719abfbbe708bf766240162baabb17aac5a8f6d9a8d9e36983d5514 | 0,95236 |

Public hiển thị giảm 0,00001 so với file gốc. **Không thể quy toàn bộ mức giảm cho penalty320** vì control tái huấn luyện khác file gốc và chưa có Public của control này. Spearman control/gốc = 0,9999738894, mean absolute delta logit = 0,0145433; chênh lệch do train lại là có thật. Không cần dùng thêm lượt submit để đưa ra quyết định hiện tại: candidate chưa đủ bằng chứng thay bản gốc.

## Vì sao chạy nhiều giờ

Cộng thời gian fit ghi trong runtime.csv: **24.425,02 giây ≈6 giờ 47 phút**. Đây là tổng các khoảng fit được ghi, không phải phép đo toàn bộ wall-clock của phiên.

| Phần | Thời gian ghi nhận |
|---|---:|
| L1: 3 outer scopes + full-refit | 22.382,86 giây ≈6 giờ 13 phút; **91,64%** |
| Sáu nhánh L2, cộng mọi scope | 1.981,45 giây ≈33,02 phút |
| Smoother160 | 33,67 giây |
| Smoother320 mới | **27,05 giây** |

Toàn bộ runtime ghi FITTED_HERE cho L1/nhánh chung; không reuse cache NB17. Phần thử penalty mới rất ngắn; xây lại nền chiếm gần hết thời gian. Thêm GPU không tự loại bỏ những fit L1 chạy CPU hoặc yêu cầu nhiều folds. Dữ liệu này không chứng minh hay bác bỏ tuyên bố tốc độ máy local của người bạn nếu chưa benchmark cùng công việc/cache.

## Cache thật đã đủ cho NB20 CPU

Đã xác minh bốn scopes outer0/1/2/full_refit; mỗi outer fit466640/query233320, full fit699960/query299984. Fit/query ID không giao nhau, nhãn đúng train, source/runtime/seeds/folds/weights/order branches khớp notebook19 và expected_cache_source của NB20. Source Python trong ZIP trùng byte source đã nhúng ở NB19. Các array được đọc với allow_pickle=False.

**Có thể chạy NB20 bản CPU cache-only hiện tại** với competition + chính `results_h19.zip` này. NB20 dựng lại **control160**, không dùng candidate320 làm baseline. Nó không fit lại L1/L2/smoother. NB21 dùng `results_h20.zip`, cũng CPU. Chưa đo thời gian FULL của NB20/21 trên Kaggle; audit chỉ xác minh input tương thích, không giả báo đã chạy FULL.

1. Import `notebooks/20_Experimental_Fixed_Rank20.ipynb` bản CPU hiện tại, chọn CPU, AUTO, gắn competition và ZIP19. Nếu có nhiều caches, đặt CACHE_INPUT ở cell cấu hình.
2. Tải `results_h20.zip` về để kiểm tra OOF; dùng nó làm input cho `notebooks/21_Experimental_Conditional_Rank20.ipynb` nếu chạy đối chiếu tiếp.
3. Candidate tương ứng là `submission_h20_global_rank20.csv` và `submission_h21_conditional_rank20.csv`. `submission.csv` vẫn là Experimental gốc0,95237. Không submit lại file mặc định để thử thay đổi mới.

Hai phép thử này đã đăng ký từ trước: rank80/20 toàn batch held và rank80/20 trong bốn nhóm predictor cố định. Không fit/tune trọng số theo Public, không LLM. Không tạo notebook/hyperparameter sweep mới trong lượt kiểm kết quả19.

## Chẩn đoán nhóm, chỉ dùng để đọc lỗi

Nhóm = 2*(cvv_retry_count>0)+any(six risk flags), công thức đã dùng trong H21 trước khi nhận kết quả này.

| Nhóm | Số dòng | Fraud | Delta AUC nội nhóm, ppm | Đóng góp vào delta global qua positive anchors, ppm |
|---|---:|---:|---:|---:|
| 0 | 505.945 | 1.998 | −7,105074 | −1,401830 |
| 1 | 136.143 | 3.992 | +12,787491 | +2,798315 |
| 2 | 43.210 | 1.872 | +0,167992 | +0,419753 |
| 3 | 14.662 | 3.827 | +2,701038 | +0,421742 |

Các delta AUC nội nhóm không cộng thành delta toàn bộ. Cột positive anchors có tính cả so sánh với negative ngoài nhóm, cộng lại đúng +2,237980 ppm. Đây là phân tích mô tả sau thí nghiệm; không dùng để chọn trọng số/gating hậu nghiệm rồi tuyên bố validation độc lập.

## Tái kiểm và artifact

Lệnh đã chạy lại từ đầu trong process mới:

```powershell
& 'C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 'outputs/19_smoother_l2/analyze_full_h19.py'
```

Exit0, lần kiểm cuối khoảng15,42giây. Script đầu tiên cần sửa tên cột của artifact NB17 từ fold sang outer_fold; sau sửa và bổ sung fingerprint NB20, toàn bộ kiểm tra chạy lại đạt. Không sửa notebook19 hoặc ZIP gốc.

Artifact: `outputs/19_smoother_l2/full_results_20261130/analysis_summary.json`, `archive_member_hashes.csv`, `recomputed_metrics_by_fold.csv`, `submission_integrity.csv`, `scope_integrity.csv`, `smoother_diagnostics.csv`, `test_prediction_comparisons.csv`, `risk_group_deltas.csv`, `runtime_breakdown.csv`.
