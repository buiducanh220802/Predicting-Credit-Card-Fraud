# Hướng sau NB28 và lựa chọn NB29

NB24 Public **0.95239** vẫn là mốc. Nhánh tinh chỉnh LocalRisk/smoother đã đóng sau NB28. Lượt này chọn một giả thuyết kiến trúc khác, không mở lại các phép chỉnh context, reference, curvature hoặc weight.

1. **Triển khai NB29: mô hình tuyến tính trong lá của standalone LightGBM4.** Source19 hiện dùng 4 lá hằng số, 1.600 vòng, weight 0.20 và D03-TE24 + AtomicV2. Linear leaves cho phép học độ dốc khác nhau trong từng vùng được cây chia. Khác với nhánh spline toàn cục đang có weight 0.02, đây là thay đổi mô hình trong lá của cây. Tìm trong lịch sử `linear_tree`, `linear_lambda`, linear-leaf và oblique chưa thấy phép thử trùng. Chưa có kết quả AUC FULL để khẳng định cải thiện.

2. **Để nghiên cứu sau: residual chuẩn hóa bằng khoảng phân vị có điều kiện.** Ext36 hiện có dự đoán trung bình và residual cho velocity/logamount. Một residual có thể có ý nghĩa khác nhau khi độ bất định theo hàng khác nhau. Có thể kiểm tra Q05/Q50/Q95 fit-only và residual chia cho độ rộng khoảng để mô tả bất thường ở đuôi. Cách này khác CQ12 dùng phân vị thực nghiệm trong các nhóm định sẵn, nhưng có nguy cơ trùng thông tin hoặc overfit. Chưa chọn cấu hình, viết mã hay train hướng này.

NB29 dùng A/B trên cùng ma trận chuẩn hóa bằng mean/std của phần fit. Giữ seed 42, CPU, 1.600 vòng và tham số cây gốc; đặt `linear_lambda=40` chung cho cả hai arm, tham số này không tác động tới arm hằng số. Chỉ `linear_tree=False/True` khác nhau giữa A và B. Ghi riêng drift của A so cache thô, và chỉ cộng `0.20 × (B−A)` vào NB24. Không dùng L1 làm base_margin vì đây là nhánh standalone.

Nguồn cơ chế: [LightGBM linear_tree](https://lightgbm.readthedocs.io/en/stable/Parameters.html#linear_tree) và [linear_lambda](https://lightgbm.readthedocs.io/en/stable/Parameters.html#linear_lambda). Tài liệu khuyến nghị rescale dữ liệu cho linear leaves và lưu ý mức dùng bộ nhớ tăng. Shared scaling là phần chung của A/B; không quy drift do scaling cho hiệu ứng linear leaves.

Chỉ một notebook và một candidate. Gate so NB24 giữ nguyên: pooled ≥15 ppm, macro ≥10 ppm, ít nhất 2 folds dương, worst ≥−25 ppm, delta logloss ≤2e−6 và delta AP ≥−1e−4. Không chọn từ smoke hoặc dò Public; không LLM/API/embedding ngôn ngữ/nhãn LLM. Các hướng kNN, density, model bank, dữ liệu nguồn 20k, conditional 2D grid và posterior LocalRisk sang LGB4 đã có lịch sử, không lặp nguyên cấu hình.
