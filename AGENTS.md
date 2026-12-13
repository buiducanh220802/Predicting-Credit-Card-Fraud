# Agent của dự án Kaggle S6E11

## Mục tiêu và hai mốc cố định

Chủ dự án tự phát triển các phiên bản. Mục tiêu là tìm một thay đổi có thể cải thiện ROC-AUC so với Grandmaster gốc và bản phối 80% Grandmaster + 20% V5.1 full refit. Dùng notebooks trong references/ để đọc mã, CSV trong kaggle_inputs/ để nhận diện đúng đầu ra. Giữ nguyên bản gốc. Agent làm trong notebooks/, outputs/ và reports/ của workspace.

- A là final_release/Grandmaster/submission.csv trong S6E11_Three_Submitted_Solutions_Archive.zip, đã sao chép nguyên byte thành kaggle_inputs/gm_test.csv. SHA-256 de75abde42048336046c2400f320ff4deaab00f4194985479f919da2375e9a22.
- Thành phần V5.1 là s6e11_v5/full/refit/submission_v5_full_refit.csv trong V5.1.zip, ở đây là kaggle_inputs/v51_refit_test.csv. SHA-256 10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816. File cạnh nó có tên submission_v3_fold_average.csv là một đầu ra khác.
- B là sigmoid(0.8 * logit(A) + 0.2 * logit(V5.1)). Giữ hai mốc A và B riêng. Xác minh ID và thang dự đoán trước mọi phép ghép.
- Trong dự án đã có so sánh V7.3 giữa 3 và 5 inner folds. Kết quả lưu trước đây của stack trên 10 outer folds: 0.95129101 và 0.95127991, inner5 thắng 2/10 folds. Kết quả này không phải OOF của blend B. Chỉ lặp thí nghiệm khi có giả thuyết mới.

## Cách làm trong mỗi lượt

1. Đọc START_HERE.md, các notebook tham chiếu có liên quan và kết quả cũ người dùng đặt vào runs/. Lần đầu chạy notebook 00 qua run_smoke.py. Kiểm tra output bằng cách đọc lại CSV.
2. Ghi vào reports/experiment_log.md tên một giả thuyết, đúng một thay đổi, đối chứng, metric và dữ liệu cần để bác bỏ giả thuyết. Tự tìm một hướng có căn cứ từ code/kết quả cũ. Một lượt bàn giao một notebook. Nếu đã có notebook hoặc kết quả thử cùng giả thuyết, dùng lại trước khi viết mới.
3. Viết notebook độc lập trong notebooks/. Mọi logic cần chạy trên Kaggle phải nằm trong notebook hoặc trong input mà hướng dẫn đã nêu rõ. Khai báo input, package, accelerator và tên tệp đầu ra. Dùng cell Python thuần để run_smoke.py chạy được. Trên máy cá nhân chỉ dùng smoke_inputs/, CPU, một seed, tối đa 5 phút; notebook có train được dùng tối đa 4.096 dòng train, 512 dòng test, hai fold và số vòng nhỏ. Giới hạn số thread của từng estimator. Không chạy notebook tham chiếu nguyên bản trên máy cá nhân; các bản này có cấu hình huấn luyện riêng.
4. Đánh giá thí nghiệm cần nhãn bằng OOF (dự đoán cho từng dòng train từ mô hình chưa học dòng đó). So sánh trên đúng ID, fold, seed; fit mọi phép biến đổi phụ thuộc nhãn bên trong fold. Để so kiến trúc với Grandmaster, đọc đúng fold cũ từ artifact nếu có. Tách biệt baseline 10-fold và full refit. Không dùng output test/full-refit để tự tạo OOF, không dùng điểm mẫu nhỏ để chọn mô hình thắng. Nếu thiếu OOF, notebook FULL phải tạo OOF phù hợp trên Kaggle hoặc nêu rõ lý do phép thử chỉ so được đầu ra trên test và chưa thể xác nhận tăng ROC-AUC.
5. Nếu thiếu train cho smoke, kiểm tra các input phù hợp trong workspace. Có thể tạo fixture nhỏ ghi rõ là tổng hợp để kiểm tra nhánh kỹ thuật còn thiếu; liệt kê nhánh thật và nhánh mô phỏng trong log. Nếu thiếu dependency thực sự cho thuật toán, nêu rõ phần nào chưa chạy. Chỉ ghi PASS cho phần đã chạy. Nếu cần sửa, tự sửa và chạy lại trong giới hạn.
6. Chạy lại từ đầu trong process mới. Kiểm tra ID đầy đủ, duy nhất và trùng tập với sample_submission, thứ tự đúng, hai cột id,is_fraud, dự đoán hữu hạn trong [0,1]. Local đặt tiền tố smoke_ cho kết quả. FULL chỉ kích hoạt trên Kaggle. Ghi log kèm đường dẫn notebook, số dòng, thời gian, lệnh kiểm thử, giả thuyết, output thật, phần cần kiểm chứng trên Kaggle. Khi có dữ liệu nhãn, lưu OOF, điểm gộp và điểm từng fold.
7. Dừng khi đã có notebook đã smoke-test và hướng dẫn nhập vào Kaggle. Chủ dự án tự gắn input, chạy FULL, xem kết quả và submit. Môi trường local không cần tài khoản hoặc token Kaggle. Không chạy Kaggle CLI/API, push kernel, submit, hoặc thao tác trình duyệt lên Kaggle. Khi người dùng đưa kết quả vào runs/, phân tích rồi lập lượt tiếp theo.

Nếu chia việc giữa nhiều mô hình, dành quyền sửa notebook cho một mô hình. Mô hình thứ hai đọc notebook và log, rà leakage, fold, ID, đường dẫn và tính độc lập khi chạy trên Kaggle. Gửi nhận xét cụ thể về cell cần sửa cho mô hình triển khai.
