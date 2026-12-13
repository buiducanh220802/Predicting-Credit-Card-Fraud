# Prompt tiếp tục S6E11 — cập nhật 08/12/2026

Bản hiện hành sau NB37 FULL, private tốt nhất đã đo **0,94882**.
Bản prompt lịch sử đã lưu tại `outputs/37_mldl_blend/handoff_archive_20261208/PROMPT_S6E11_Next_Experiment_before_NB37.md`.

Tiếp tục dự án Kaggle S6E11 tại D:\Antigravity_S6E11. Đọc AGENTS.md, START_HERE.md,
reports/CHAT_HANDOFF_20261208.md, reports/40_NB37_FULL_Results_20261208.txt,
reports/41_Next_Experiment_Direction_20261208.txt và phần cuối reports/experiment_log.md
(R40/R41). Ưu tiên evidence đã audit, không đọc lại toàn lịch sử hoặc tải lại Drive
nếu không có câu hỏi cụ thể cần giải quyết.

Mục tiêu hiện tại là tìm thay đổi vượt PRIVATE 0,94882 của NB37 blend logit
50%C68 +50%ML/DL tái tạo, đồng thời giữ khả năng tổng quát. Không đồng nhất tăng
OOF/public với tăng private; điểm private là tôi báo, không phải nhãn test.

Kết quả tôi đã xác nhận:
- C61 Ultimate gốc: private0,94861/public0,95158.
- C68 cải tiến: private0,94868/public0,95163.
- NB37 75%C68/25%M_rebuilt: private0,94880.
- NB37 50%C68/50%M_rebuilt: private0,94882, tốt nhất đã đo.
- M_rebuilt riêng chưa có điểm; 0,94862 là của CSV ML/DL cũ đã mất, không chuyển
  sang bản tái tạo. Public hai blend chưa được cung cấp.

Hai output FULL mới nhất là outputs_kaggle/nb37_metrics.zip và results_nb37.zip,
đã audit xong: FULL_COMPLETE_EXPERIMENTAL, 51mainunits/81cache, 699960train/
299984test,10fold, runtime khoảng3h50. Audit553checksPASS,0model fitslocal.
Không coi NB37 còn chờFULL, không train lại để đọc kết quả.

File đúng để dùng nằm tại outputs/37_mldl_blend/received_20261208/:
- submission_c68_50_m50.csv (mốc0,94882), SHA256
  fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0.
- submission_c68_75_m25.csv (0,94880), SHA256
  d1d00d85b6b4e592b07e500b306c10c1131baa3fbcc202addbb5ddfa4500189d.
- submission_mldl_rebuilt.csv (chưa điểm), SHA256
  dfc7168c1b18f95121ba93772e57aa72f9f0b1ee17d3f6cd71c0118a4ea0bf75.
- submission.csv và submission_c68_original.csv vẫn là C68, SHA256
  8dc97054271df775f4b0ea266934ef8f75de319aac8b348c2956610cfa2e60bb;
  KHÔNG phải bản50/50. Xem best_measured_reference.json và audit_result.json.

M OOF thực tế có sẵn: mldl_oof_with_ids.csv, pooledAUC0,9517736692,
LL0,0438000824; đủID/nhãn/foldSKF10seed2026. Nhưng legacy metaCV tái dùng
globalbaseOOF, chưafullynested và chưa trực tiếp đánh giá productionCV/refit.
C68 từng tínhOOF nhưng thiếu vector cuối tương thích/đúnglineage. Chưa có
blendOOF phù hợp. Không ghép test/full-refit để tự tạoOOF; không so hai số
OOF khácfold/recipe như một phép thử kiến trúc đồng nhất.

Nhiệm vụ đầu tiên: đọc hiểu rồi đề xuất hướng cải tiến tiếp theo và giải thích
vì sao, lấy50/50đã đo làm đối chứng. Phân biệt bước chẩn đoán (đo M riêng bằng
CSV có sẵn) với cải tiến mô hình thật. Ưu tiên nghiên cứu phối hai pipeline dựa
trênvalidation tương thích; kiểm tra khả năng tái dùng cache/export trước khi
đề xuất train lại. Nếu chọn chính sách trọng số mới, phải tách chọn ởvòngtrong
và đánh giá ởvòngngoài, nói rõ giới hạn meta/refit và chi phíKaggle.

Đừng mặc định tỷ lệ40/60,25/75 hay NN16->32 đã được chọn. Hai blend hơn nhau
chỉ0,00002, không đủ kết luận tỷ lệ tối ưu; không quétprivate hoặc fit đường
cong từ3điểm. Cũng chưa có bằng chứng quy mức tăng cho riêngRealMLP. Có thể
đề xuất hướng khác nếu code/kết quả hỗ trợ, nhưng phải ghi một giả thuyết,
đúng một yếu tố thay đổi, đối chứng, metric và dữ liệu để bác bỏ.

Chưa cần tạo notebook ngay trong bước đề xuất này. Nếu sau đó tôi yêu cầu tạo,
mỗi lượt chỉ một notebook tự chứa, giữ nguyên bản gốc, smokeCPU/processmới
đúng AGENTS (<=4096train/512test,2fold,1seed,ítvòng,capthreads,<=300giây).
Nêu đúng dependency/nhánh thật chưa chạy; fixture tổng hợp không chứng minh
mô hình hoặc tăng AUC. Bàn giao input/package/accelerator/output choKaggle.
Tôi tự chạy FULL và submit; không dùng Kaggle CLI/API/browser hoặc push kernel.

Không lặp H33 đã loại; không lặp NB35 100%fullrefit (private0,94858 thấp hơn
70/30=0,94861). NB36 đã tạo/smoke nhưng chưa có FULL, đừng tạo trùng hoặc gán
điểm cho nó. Giữ A/B theo AGENTS riêng với C61/C68/NB37.
