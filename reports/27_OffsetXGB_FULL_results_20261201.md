# NB27 FULL — kết quả và quyết định 01/12/2026

**Giữ NB24 Public 0.95239. NB27 INCONCLUSIVE, chưa qua gate.** Cập nhật sau audit: người dùng đã submit và gửi ảnh xác nhận đúng `submission_h27_offset_local_risk.csv` đạt Public **0.95239**. Private chưa biết. Điểm Public hiển thị bằng nhau không làm thay đổi gate OOF đã đăng ký.

Tính lại từ 699.960 dự đoán OOF đúng Outer3 seed2027, ID/nhãn và anchor NB24; full refit test 299.984 dòng tách riêng.

| Chỉ số | NB24 | NB27 | Delta |
|---|---:|---:|---:|
| Pooled ROC-AUC | 0.950897680630 | 0.950904218441 | +6.537812 ppm |
| Macro delta AUC | — | — | +6.408398 ppm |
| Logloss | 0.044083985016 | 0.044081982565 | -2.00245113207e-06 |
| AP | 0.533965663634 | 0.533990171557 | +2.45079228995e-05 |
| Brier | 0.010690545919 | 0.010690325916 | -2.20003512554e-07 |

| Outer fold | Delta AUC, ppm |
|---|---:|
| 0 | +11.201161 |
| 1 | +4.340842 |
| 2 | +3.683192 |


3/3 folds dương, nhưng pooled 6.538<15ppm và macro 6.408<10ppm. Các tiêu chí số folds dương, worst>=−25ppm, delta logloss<=2e−6, delta AP>=−1e−4 đều qua. Không hạ gate sau khi có kết quả. CI95% paired fixed-score [-2.546170, +15.621794]ppm còn chứa 0; không bao gồm bất định refit/selection/Private.

Control A so với XGB cache19 **trùng từng phần tử trên cả 3 outer scopes và full_refit**, mean/RMSE/max_abs drift đều 0. Source/helper hash, params224/depth3/lr.025, seeds8337/2026/42, margin và feature166→170 đúng phép thử đã đăng ký. Đây là bằng chứng tái lập đối chứng tốt; lợi ích candidate nhỏ không xuất phát từ drift control. Chưa tách hiệu ứng tín hiệu 4 cột khỏi thay đổi column sampling, như giới hạn đã đăng ký.

Audit chỉ đọc artifact và tính metric, không train mô hình hay chạy FULL features local: 26.41s. ZIP CRC/26 members/source/ID/nhãn/fold/fit-query disjoint/inner assignment seed2026/paired formula/4CSV đều PASS. NB24 anchor, năm nhánh còn lại và smoother128 giữ nguyên được xác minh qua công thức z27=z24+.24*(zB−zA). Manifest/code được đối chiếu với notebook local và source19; không thực thi code từ ZIP. Không phát hiện import LLM trong source nhúng. FULL báo cuda, XGB3.4.1, LGB4.6.0, threads6; artifact không có GPU hardware log hoặc per-seed model nên không xác nhận độc lập GPU thực dùng hay từng fitted tree. Không có proxy trong FULL.

Tổng thời gian ghi cho bốn scopes 459.419s (~7.66 phút); không phải wall-clock cả phiên. Test NB27/NB24 Spearman 0.999997602682; top3000 thay 2 ID. Chênh test không chứng minh tăng AUC.

- Candidate: `submission_h27_offset_local_risk.csv`, SHA256 `28673badebe61c72490f383698b39767fc3f20407b844b57adca6be48d685e50`. Public **0.95239**, user xác nhận bằng ảnh ngày 01/12/2026.
- Default `submission.csv` và `submission_nb24_public_095239.csv`: NB24 nguyên byte, SHA256 `aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709`. Nộp lại default không phải thử NB27.
- ZIP27: `f9245f4a60d3010bcf42bc04d00d2fb50c63139e62dac892765a36cab4d54c0b`, 88671302 bytes. Originals không bị sửa.

Khuyến nghị tại thời điểm audit trước submit là không nộp NB27 chỉ để dò Public. User sau đó đã nộp và báo 0.95239; không quét thêm Public. Giữ bằng chứng tăng nhỏ ở trạng thái INCONCLUSIVE; chưa chọn thay NB24, không tự quét weights/seeds/depth hoặc trộn thêm NB25. Không tạo notebook28 trong lượt audit này; muốn lượt tiếp cần một giả thuyết mới có căn cứ và đăng ký trước kết quả. Không suy ra toàn bộ xử lý dữ liệu đã kịch trần. A/B lịch sử và baseline10fold giữ riêng.

Bằng chứng: `outputs/27_offset_local_risk/full_results_20261201/analysis_summary.json`, `recomputed_fold_metrics.csv`, `control_drift.csv`, `scope_checks.csv`, `submission_integrity.csv`, `archive_member_hashes.csv`. Script: `outputs/27_offset_local_risk/analyze_full_h27.py`.
