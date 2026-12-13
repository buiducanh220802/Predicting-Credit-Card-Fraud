# Sau Public NB27 — hướng tiếp theo cần kiểm định

Ngày 01/12/2026. NB27 đúng file submission_h27_offset_local_risk.csv Public0.95239 theo ảnh user; OOF +6.538ppm, macro+6.408ppm, chưa qua gate15/10. NB24 vẫn là mốc. Không xem cùng điểm hiển thị là bằng dự đoán hoặc đã chạm trần.

## Hướng ưu tiên: phạt độ cong riêng bốn đường LocalRisk24

Đây là đề xuất nghiên cứu, **chưa triển khai NB28, chưa smoke/train, chưa có delta AUC**. User hiện hỏi hướng mới; chưa tự mở thí nghiệm mới hoặc dò Public.

NB24 dùng bốn raw LocalTargetRisk qua20 hat bases trong tổng128columns. Ridge hiện phạt độ lớn hệ số chuẩn hóa, không trực tiếp phạt đường cong đổi hướng mạnh. Đọc hệ số đã lưu (không fit) cho thấy9/16 khoảng giữa knot có khác dấu slope giữa3outer folds; theo amount/hours/distance/balance lần lượt2/2/3/2. Ví dụ slope cuối của balance là −1.083/+0.984/+0.308; distance −0.775 tới+1.896 ở đoạn cuối. Những con số này là diagnostic trên thang correction trước weight.24, không chứng minh overfit, không phải ngưỡng chọn theo nhãn và không xác nhận vùng đuôi có đủ support. Residual correction sau offset không bắt buộc đơn điệu: không áp ràng buộc tăng tùy tiện.

Một thay đổi nếu triển khai: giữ128feature/basis/normalization/priors/cross-fitting, offset L1 và sáu branches/weights NB24; thêm penalty sai phân bậc hai **chỉ trên20coefs của4LocalRisk curves**, làm các knot lân cận chia sẻ thông tin. Giữ L2 gốc160; không làm lại H19 tăng toàn bộ160→320. Định nghĩa D gồm4blocks second-difference3x5; S=diag(1/stored_scale20); Q=S D^T D S, normalize Q vềtrace20. Thêm0.5*lambda*theta20^T Q_norm theta20, lambda=160*n_fit/466640 như L2 gốc. Tỷ lệ1 cố định trước kết quả; không quét lambda/knot/features/weights. Không yêu cầu đường phải tăng. Old108coefs có thể đổi khi joint refit; feature/basis và model nền giữ nguyên. Đây là đổi regularization, không phải feature/context/reference matching mới.

Đối chứng NB24 matched Outer3 seed2027; FULL chỉ Kaggle. Lấy lại cache19 và anchor24, chỉ fit bốn smoother nhỏ, không train L1. Candidate z24+.24*(correction_curvature−correction24); defaultsubmission.csv vẫn nguyên byte NB24. Gate15ppm pooled/10macro/≥2foldpositive/worst≥−25ppm/LL≤2e−6/AP≥−1e−4 giữ nguyên. Không qua thì giữ NB24, không tìm lambda theo Public. Smoke CPU/seed42/2folds/≤4096train512test/300s qua notebooks/run_smoke.py, kiểm gradient và đọc lại CSV nếu bắt đầu triển khai.

Giới hạn: chưa phải nguồn thông tin mới; kỳ vọng phải thận trọng sau các delta biên nhỏ. Đường cong đảo dấu có thể đúng do tương quan với L1/feature khác; curvature có thể xóa tín hiệu tốt. Chỉ paired OOF mới bác bỏ/xác nhận lợi ích. Nhãn development đã dùng nhiều lần, CI/OOF không phải bảo đảm Private.

## Những hướng đã loại khỏi đề xuất

- Chuyển posterior local-risk sang LGB4: cơ chế gần đã thử trong experiments/atomic_label_extension.py, kết quả−12.6ppm theo ATOMIC_SUPPORT_V2.md. Priors cũ256/128 và stratified inner khác200/40/permutation24, nên không gọi là cùng cấu hình; lịch sử âm vẫn không đủ căn cứ chỉ đổi nhánh để thử tiếp.
- H25 context/H26 mean-reference, tăng ridge đồng loạt320, rank20, ngân hàng model, kNN/hard-pair, full density, DigitCNN và conditional2Dgrid đã có kết quả; không lặp nguyên cấu hình.
- Không gộp NB25/NB27 hoặc tối ưu weights từ các OOF đã xem. Không LLM/API/embedding/LLM labels.

Nguồn: reports/HANDOFF_S6E11_AFTER_NB26_20261130.md; reports/27_OffsetXGB_FULL_results_20261201.md; outputs/audit_final95237/source/research_s6e11_chatgpt_breakthrough/reports/{PRIOR_EXPERIMENTS,NEW_RANKING_SIGNAL_EXPERIMENTS,ATOMIC_SUPPORT_V2,FULL_REFIT_STABILITY_AUDIT,VALIDATION_LOCK_ROUND3}.md; source smooth_offsets và coefficients trong results_h24.zip.

Diagnostic lưu tại outputs/27_offset_local_risk/full_results_20261201/nb24_localrisk_curve_slopes.csv và nb24_curve_shape_audit.json. Đây là audit hệ số, không phải một phép huấn luyện FULL local.
