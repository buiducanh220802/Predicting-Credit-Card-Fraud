# Bộ kiểm kê mô hình V1 → V3 → V5.1 — bước 1

**[Từ repo]** Bàn giao ngày 13/12/2026. [Tệp yêu cầu](C:/Users/ADMIN/Downloads/Prompt_Codex_Deep_Dive_Models_V1_V3_V51.md), phần “Quy trình”, bước 1, đặt mốc dừng ngay sau kiểm kê. Các file ở đây hoàn thành mốc đó; chưa phải bộ giáo trình bước 2–5.

Mục lục: [Đọc gì trước](#read) · [Đã kiểm gì](#checked) · [Giới hạn và điểm dừng](#limits) · [Mọi file đã tạo](#files).

<a id="read"></a>
## Đọc gì trước

| File | Nội dung |
| --- | --- |
| [Từ repo] [00_model_inventory.md](00_model_inventory.md) | Danh sách V1; 10 thành viên V3/V5.1; bảy biến thể V3 không giữ; encoder, ensemble, meta và selector; legacy; nguồn cell/dòng và mâu thuẫn. |
| [Từ repo] [99_verification_log.md](99_verification_log.md) | 45 khẳng định đối chiếu source, phạm vi PASS và lệnh tái lập; không đánh đồng với việc train FULL. |
| [Từ repo] [inventory_audit.json](evidence/inventory_audit.json) | 147 phép kiểm, shape/thang prediction, SHA, CSV, rounds, smoke và hash nguồn trước/sau. |
| [Từ repo] [source_manifest.json](evidence/source_manifest.json) | Hash notebook, nguồn của script sao nguyên byte, danh mục research ZIP và bản đồ cell từ 0/từ 1. |
| [Từ repo] [inspect_sources.py](labs/inspect_sources.py) | Script thư viện chuẩn để đọc, parse và trích nguồn phục vụ kiểm kê; không import/run source training. |
| [Từ repo] [verify_inventory.py](labs/verify_inventory.py) | Audit nguồn/artifact và chạy baseline00 trên bản sao nguyên byte bằng runner nguyên byte trong thư mục tạm thuộc báo cáo. Dùng NumPy/pandas có sẵn. |

<a id="checked"></a>
## Đã kiểm gì

**[Từ repo]** Lần audit thành công hiện tại lưu trong JSON/log đi kèm: source, 21 file frozen bank khớp SHA, member order, array shape/finite/thang, năm refit seed caches, công thức median pilot×1.10 và CSV gốc. Chỉ đọc các artifact lớn; không huấn luyện hoặc tính lại ROC-AUC OOF.

**[Từ repo]** Smoke dùng 512 ID test thật trong smoke_inputs, CPU, không train. Đã đọc lại ba prediction CSV và xác nhận hai cột id,is_fraud, ID đầy đủ/duy nhất/đúng thứ tự, finite, [0,1] và công thức phối theo ID dù fixture V5.1 đã xáo thứ tự. Các file `smoke_*.csv` chỉ là output kỹ thuật trên mẫu; không phải submission FULL.

**[Từ repo]** `evidence/source_views/` là nguồn để tra, không chạy như bài thực hành. Các file V1/V3/V51/baseline00_code.py nối code các cell và ghi tiêu đề cell; script research được sao nguyên byte từ ZIP. Không sửa notebook, report, CSV, ZIP cũ. Thư mục tạm smoke đã dọn, output giữ dưới evidence/smoke/.

<a id="limits"></a>
## Giới hạn và điểm dừng

**[Từ repo]** Bảng kiểm kê xác định được thuật toán và vai trò của mọi thành viên final. ⚠️ KHÔNG TÌM THẤY source legacy E0–E7 đóng gói cùng research_v3.zip; các mốc legacy chỉ được mô tả đến mức tài liệu audit hỗ trợ. ⚠️ KHÔNG TÌM THẤY OOF riêng đánh giá policy full refit V5.1 trong V5.1.zip; không gán điểm OOF V3 cho nó.

**[Suy luận]** Ba chỗ nên học kỹ nhất ở bước sau là phạm vi OOF/meta-CV, cách ba thư viện cộng GLM offset, và việc áp meta học từ score CV sang score full refit. Bảng kiểm kê đã chỉ đúng các cell cho cả ba cơ chế.

**[Từ repo]** Đang dừng ở bước 1 theo tệp yêu cầu. Chưa tạo các bài giảng từng mô hình, ví dụ tính tay, 40 câu tự kiểm tra, 10 bài tính, pipeline xuyên suốt, DOCX hoặc ZIP giáo trình. Hai script trong labs/ hiện là công cụ kiểm kê, không phải bộ lab mô phỏng các thuật toán ở bước sau.

<a id="files"></a>
## Mọi file đã tạo

**[Từ repo]** Danh sách đường dẫn tuyệt đối của mọi file giữ lại ở bước 1 được ghi dưới đây; không bao gồm workspace tạm đã dọn.

<!-- GENERATED_FILE_LIST -->
- [Từ repo] [00_model_inventory.md](D:/Antigravity_S6E11/reports/deep_dive_models/00_model_inventory.md)
- [Từ repo] [99_verification_log.md](D:/Antigravity_S6E11/reports/deep_dive_models/99_verification_log.md)
- [Từ repo] [evidence/inventory_audit.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/inventory_audit.json)
- [Từ repo] [evidence/smoke/smoke_baseline_grandmaster.csv](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/smoke/smoke_baseline_grandmaster.csv)
- [Từ repo] [evidence/smoke/smoke_candidate_probability_80_20.csv](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/smoke/smoke_candidate_probability_80_20.csv)
- [Từ repo] [evidence/smoke/smoke_diagnostics.csv](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/smoke/smoke_diagnostics.csv)
- [Từ repo] [evidence/smoke/smoke_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/smoke/smoke_stdout.txt)
- [Từ repo] [evidence/smoke/smoke_submission.csv](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/smoke/smoke_submission.csv)
- [Từ repo] [evidence/source_manifest.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_manifest.json)
- [Từ repo] [evidence/source_views/baseline00_code.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/baseline00_code.py)
- [Từ repo] [evidence/source_views/build_v3_notebook.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/build_v3_notebook.py)
- [Từ repo] [evidence/source_views/exp_a4_b6.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/exp_a4_b6.py)
- [Từ repo] [evidence/source_views/exp_a_glm.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/exp_a_glm.py)
- [Từ repo] [evidence/source_views/exp_b_lgb.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/exp_b_lgb.py)
- [Từ repo] [evidence/source_views/exp_c_xgb.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/exp_c_xgb.py)
- [Từ repo] [evidence/source_views/exp_d_cat_ebm.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/exp_d_cat_ebm.py)
- [Từ repo] [evidence/source_views/exp_e_ensemble.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/exp_e_ensemble.py)
- [Từ repo] [evidence/source_views/experiments.jsonl](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/experiments.jsonl)
- [Từ repo] [evidence/source_views/V1_code.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/V1_code.py)
- [Từ repo] [evidence/source_views/V3_code.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/V3_code.py)
- [Từ repo] [evidence/source_views/v3_engine.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/v3_engine.py)
- [Từ repo] [evidence/source_views/v3_manifest.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/v3_manifest.json)
- [Từ repo] [evidence/source_views/v3_tree_features.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/v3_tree_features.py)
- [Từ repo] [evidence/source_views/V51_code.py](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/V51_code.py)
- [Từ repo] [evidence/source_views/winning_tree_fe_flags.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/source_views/winning_tree_fe_flags.json)
- [Từ repo] [labs/inspect_sources.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/inspect_sources.py)
- [Từ repo] [labs/verify_inventory.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/verify_inventory.py)
- [Từ repo] [README.md](D:/Antigravity_S6E11/reports/deep_dive_models/README.md)
