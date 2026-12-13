# Sau NB28 — dừng nhánh tinh chỉnh LocalRisk/smoother hiện tại

Ngày 01/12/2026. **Giữ NB24 Public0.95239. NB28 bị loại theo gate OOF đã đăng ký. Có đủ căn cứ thực dụng để dừng các tinh chỉnh nhỏ quanh LocalRisk/smoother hiện tại. Chưa có bằng chứng xác lập trần ROC-AUC toàn bài toán hoặc Private.**

## NB28 đã kiểm lại từ từng dòng

699.960 OOF đúng ID/y/Outer3 seed2027 khớp cache19/anchor24; 299.984 test full-refit riêng. Nguồn nhúng khớp notebook28, CRC và4CSV schema/id/order/unique/finite[0,1] PASS; no source từ ZIP được thực thi. 128basis/norm/parentcoefs/inner assignment giữ nguyên; penalty Q đúngtrace20/rank12/PSD, chỉthêmtrên20coefs; candidate công thức z24+.24*(correction28−correction24) đúng. Không modelfit/FULLfeatures local; audit11.71s.

- NB24 AUC 0.950897680630; NB28 0.950896508875; delta **-1.171755ppm**, macro **-0.987558ppm**.
- Delta từng fold **-0.858099/-2.743233/+0.638659ppm**; 1/3fold dương.
- Logloss delta +2.36569642695e-07; AP delta -5.91399668348e-07, đều hơi kém.
- Fixed-score CI95% [-3.249026,+0.905517]ppm, còn chứa0. REJECT là quyết định theo gate; không khẳng định curvature âm ở mọi refit.
- Penalty làm giảm đại lượng theta_Q_theta trên bốn scopes: outer0 44.89%, outer1 49.25%, outer2 59.34%, full_refit 53.34%. Đúng cơ chế làm trơn đã tác động, nhưng metric không tăng; không phải lỗi chưa áp dụng penalty. 9/16đoạn khác dấu slope trước đó không đủ để kết luận overfit; giả thuyết làm trơn này chưa được kết quả ủng hộ.
- Optimizer thành công54/50/54/51iterations, dừng theo ftol gốc; gradient max0.042–0.067, chưa đạtgtol. Không thử lại tolerance/strength sau khi xem metric. Điều kiện dừng giữ như NB24, zero-strength optimizer đã smoke-parity.
- Thời gian bốn scopes ghi79.762s, không phải wall-clock cả phiên. Test Spearman 0.999999641953, top3000 thay1ID.

## Chuỗi bằng chứng so cùng NB24

| Bản | Delta OOF so NB24,ppm | Public user báo | Quyết định |
|---|---:|---:|---|
| NB24 | +0.000 | 0.95239 | KEEP_ANCHOR |
| NB25 | +8.464 | 0.95239 | INCONCLUSIVE |
| NB26 | +3.825 | 0.95237 | REJECT |
| NB27 | +6.538 | 0.95239 | INCONCLUSIVE |
| NB28 | -1.172 | 0.95239 | REJECT |


DeltaNB26 ở bảng quy về NB24; phép gate chính lịch sử của26 là soNB25. Không sửa đối chứng cũ. Public26/28 tên candidate suy từ ngữ cảnh user, không phải xác nhận tên explicit ở lượt tương ứng; default24 cũng0.95239. Candidate28 dự kiến `submission_h28_curvature_local_risk.csv`, SHA`f9bfc2fe87d2d8c6614363f97256026489c2ead01b3ca53c002c53fb9dc624c1`. User lượt này báo vẫn0.95239; Private chưa biết.

NB25/27 tăng nhỏ nhưng thiếu pooled15/macro10; NB26/28 không ủng hộ cơ chế đã thử. Nhiều kết quả dùng lại cùng nhãn development và các thay đổi không độc lập, không coi số lượt là chứng minh thống kê về một ceiling. Điểm Public chỉ hiển thị5chữsố nên bằng nhau có thể che thay đổi nhỏ hoặc hiệu ứng không chuyển sang public subset. OOF khớp cho thấy lợi ích biên hiện không đủ để đổi mốc, kể cả không dùng Public để chọn.

## Quyết định

Đóng nhánh hiện tại: không thêm context/reference matching, chuyển localrisk lần lượt sang từng branch, quét penalty/knot/weight hoặc curvature strength để săn0.95240. Không trộn các candidate chưa qua gate thành một bài mới. Giữ NB24 nguyênbyte SHA`aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709`; default28 chính là bản này. Chưa có căn cứ mở notebook29 từ cùng họ giả thuyết. Nếu nghiên cứu tiếp, cần cơ chế/nguồn thông tin khác có bằng chứng và kiểm lịch sử trước, chứ không chỉ một tham số mới; không cam kết sẽ vượt0.95239.

ZIP28 SHA`1aafb39ede1a96a8e37e2c42c14fe5390dd9c848815b71b1549fbf36d20f352e`,68238200bytes/28members. Evidence: outputs/28_curvature_local_risk/full_results_20261201/{analysis_summary.json,recomputed_fold_metrics.csv,curvature_diagnostics.csv,scope_checks.csv,submission_integrity.csv,nb24_to_28_comparison.csv,archive_member_hashes.csv}. No KaggleAPI/CLI/browser/submit, noLLM, no notebook mới hoặc localFULLtraining. A/B lịch sử và baseline10fold giữ riêng.
