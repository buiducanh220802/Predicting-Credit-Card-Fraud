# Bắt đầu đọc giáo trình mô hình V1 → V3 → V5.1

**[Từ repo]** Đây là phần tiếp tục sau khi người dùng đồng ý đi qua mốc kiểm kê bước 1. Đã biên soạn các bước 2–5: 11 bài theo họ mô hình/cơ chế, pipeline, tự kiểm tra, lab nhỏ và log kiểm chứng. Các biến thể cùng thuật toán (A1–A4, B0–B6, C0–C2, D1/D2) được dạy trong bài tương ứng thay vì sao chép lý thuyết thành nhiều file gần giống nhau.

Mục lục: [Lộ trình](#route) · [Quy ước](#labels) · [Chạy lab](#labs) · [Giới hạn](#limits) · [Danh sách file](#files).

<a id="route"></a>
## Lộ trình đọc

| File | Mục tiêu |
| --- | --- |
| [Từ repo] [00_model_inventory.md](00_model_inventory.md) | Kiểm kê đã bàn giao; phân biệt tên phiên bản và final/research. |
| [Từ repo] [01_logistic_glm.md](01_logistic_glm.md) | GLM, logistic loss, gradient, các recipe A1–A4. |
| [Từ repo] [02_lightgbm.md](02_lightgbm.md) | Cây nhỏ, Newton leaf, leaf-wise, B0–B6 và init_score. |
| [Từ repo] [03_xgboost.md](03_xgboost.md) | Hessian, lossguide, C0/C1/C2 và base_margin. |
| [Từ repo] [04_catboost.md](04_catboost.md) | Cây đối xứng, categorical, D1/D2 và Pool baseline. |
| [Từ repo] [05_histgbdt_research.md](05_histgbdt_research.md) | D3 histogram; chỗ tên script dễ làm nhầm EBM. |
| [Từ repo] [06_target_encoding_splines.md](06_target_encoding_splines.md) | Các phép học representation và kiểm scope nhãn. |
| [Từ repo] [07_rank_seed_fold_blends.md](07_rank_seed_fold_blends.md) | Rank/probability/logit và các lớp averaging. |
| [Từ repo] [08_simplex_meta.md](08_simplex_meta.md) | Meta constraints, chuẩn hóa, a/b tạm và weights. |
| [Từ repo] [09_platt_calibration.md](09_platt_calibration.md) | Calibration một cột và vì sao không tự nâng AUC. |
| [Từ repo] [10_pipeline_end_to_end.md](10_pipeline_end_to_end.md) | Ba sơ đồ có shape, một ID test thật và phân tích OOF. |
| [Từ repo] [11_logistic_meta_research.md](11_logistic_meta_research.md) | Phương án logistic stacking đã thử nhưng không chọn final. |
| [Từ repo] [12_selectors_and_rounds.md](12_selectors_and_rounds.md) | Hill climbing, pruning, bootstrap, early stopping/pilot. |
| [Từ repo] [13_glossary_and_sources.md](13_glossary_and_sources.md) | Từ điển và tài liệu chính thức đối chiếu API. |
| [Từ repo] [20_self_test.md](20_self_test.md) | 40 câu, bốn mức khó; 10 bài tính; 10 what-if; 11 phiếu ôn; đáp án và nguồn cuối. |
| [Từ repo] [99_full_verification_log.md](99_full_verification_log.md) | Kiểm chứng phần tiếp tục, scope PASS/SKIP và danh sách dữ liệu thiếu. |

**[Kiến thức nền]** Nếu mới học, có thể đọc bài 01 rồi 06 trước khi đi sang cây. Khi ôn thuyết trình, đọc pipeline và các phiếu cuối bài 20, sau đó tự nói lại ba điểm khó nhất: scope OOF/meta, quy tắc cộng offset của ba thư viện, và transfer meta CV→full refit.

<a id="labels"></a>
## Nhãn và cách đọc số

**[Từ repo]** [Từ repo] chỉ điều có trong source/log/artifact kèm locator. [Kiến thức nền] là lý thuyết/cơ chế chung. [Suy luận] là lý do thiết kế có thể có hoặc diễn giải chưa được ablation xác nhận. Cell đánh số từ 1, tính cảMarkdown. Các bảng “số tự đặt” không là điểm cuộc thi.

**[Từ repo]** Có tám dòng OOF thật từ fixture đã kiểm ID/nhãn và một ID test 699960 được theo tới các prediction đã lưu của V3/V5.1 và final CSV cả ba bản. Chỉ đọc artifact, không tính AUC trên tám dòng hoặc học weights mới từ chúng. Các khoảng thiếu serialized transforms/per-fold meta được đánh dấu, không bù bằng số giả. [Dữ liệu thật](evidence/full_course/real_examples.json).

**[Kiến thức nền]** Các lab toy dùng tám dòng để nhìn gradient, leaf, bins, encoding, standardization và prediction cuối. Optimizer toy là gradient/projected-gradient, không giả thành lbfgs/SLSQP của run gốc; cơ sở cubic hinge cũng không giả là B-spline matrix sklearn. Các phép tính đã chạy và được kiểm bằng code.

<a id="labs"></a>
## Chạy lab trên máy cá nhân

**[Từ repo]** Các lab cơ chế chỉ dùng thư viện chuẩn. Chạy một process mới từ workspace:

```powershell
python -B -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py
python -B -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py --lesson trees
python -B -X utf8 reports/deep_dive_models/labs/lab01_glm_te_splines.py
python -B -X utf8 reports/deep_dive_models/labs/lab02_boosting_histogram.py
python -B -X utf8 reports/deep_dive_models/labs/lab03_symmetric_tree.py
python -B -X utf8 reports/deep_dive_models/labs/lab04_meta_calibration.py
python -B -X utf8 reports/deep_dive_models/labs/lab05_selector.py
```

**[Từ repo]** Script đọc artifact thật cần NumPy/pandas đã có trong Python đi kèm Codex và ba ZIP nguồn gốc. `read_real_examples.py` chỉ đọc, dò ID và lấy lát cắt; không train. Không tự cài package. Lệnh thực đã chạy và thời gian ở full verification. Notebook00 của bước 1 đã smoke-test; không chạy lại notebook tham chiếu hoặc Kaggle.

<a id="limits"></a>
## Giới hạn và cách xuất

**[Từ repo]** Không tìm thấy pandoc trên PATH khi kiểm; không tự cài và chưa xuất `GiaoTrinh_Mo_Hinh_V1_V3_V51.docx`. Bản bàn giao là Markdown chỉnh sửa được, các lab và ZIP theo yêu cầu. Không có DOCX chưa render được giả đánh dấu hoàn thành.

**[Từ repo]** Thiếu source legacy E0–E7; thiếu OOF policy full-refit V5.1; thiếu per-fold meta/transforms để tái tạo mọi số từ raw của ID thật. Các điểm số OOF/public là lịch sử có nguồn, không tự biến thành private gain. Không có tuyên bố chắc chắn về hiệu quả nhân quả từng thay đổi hoặc algorithm FULL đã chạy local.

**[Từ repo]** 28 file bàn giao bước 1, bao gồm README.md, 00_model_inventory.md, 99_verification_log.md, được giữ nguyên byte như lịch sử. Hãy dùng file bắt đầu đọc này và `99_full_verification_log.md` cho trạng thái mới. Các file mới đều nằm trong reports/deep_dive_models; ZIP mới nằm tại reports/deep_dive_models.zip theo đường dẫn được yêu cầu. Không sửa nguồn gốc, không Kaggle API/CLI/browser/submit.

<a id="files"></a>
## Danh sách đường dẫn tuyệt đối

**[Từ repo]** Danh sách cuối cùng được công cụ đóng gói bổ sung sau kiểm tra nội dung và liên kết. Danh mục bao gồm cả snapshot bước 1 và mọi file mới của phần tiếp tục; không gồm cache Python tạm.

<!-- FULL_COURSE_FILE_LIST -->
- [Từ repo] [00_model_inventory.md](D:/Antigravity_S6E11/reports/deep_dive_models/00_model_inventory.md)
- [Từ repo] [00_START_READING.md](D:/Antigravity_S6E11/reports/deep_dive_models/00_START_READING.md)
- [Từ repo] [01_logistic_glm.md](D:/Antigravity_S6E11/reports/deep_dive_models/01_logistic_glm.md)
- [Từ repo] [02_lightgbm.md](D:/Antigravity_S6E11/reports/deep_dive_models/02_lightgbm.md)
- [Từ repo] [03_xgboost.md](D:/Antigravity_S6E11/reports/deep_dive_models/03_xgboost.md)
- [Từ repo] [04_catboost.md](D:/Antigravity_S6E11/reports/deep_dive_models/04_catboost.md)
- [Từ repo] [05_histgbdt_research.md](D:/Antigravity_S6E11/reports/deep_dive_models/05_histgbdt_research.md)
- [Từ repo] [06_target_encoding_splines.md](D:/Antigravity_S6E11/reports/deep_dive_models/06_target_encoding_splines.md)
- [Từ repo] [07_rank_seed_fold_blends.md](D:/Antigravity_S6E11/reports/deep_dive_models/07_rank_seed_fold_blends.md)
- [Từ repo] [08_simplex_meta.md](D:/Antigravity_S6E11/reports/deep_dive_models/08_simplex_meta.md)
- [Từ repo] [09_platt_calibration.md](D:/Antigravity_S6E11/reports/deep_dive_models/09_platt_calibration.md)
- [Từ repo] [10_pipeline_end_to_end.md](D:/Antigravity_S6E11/reports/deep_dive_models/10_pipeline_end_to_end.md)
- [Từ repo] [11_logistic_meta_research.md](D:/Antigravity_S6E11/reports/deep_dive_models/11_logistic_meta_research.md)
- [Từ repo] [12_selectors_and_rounds.md](D:/Antigravity_S6E11/reports/deep_dive_models/12_selectors_and_rounds.md)
- [Từ repo] [13_glossary_and_sources.md](D:/Antigravity_S6E11/reports/deep_dive_models/13_glossary_and_sources.md)
- [Từ repo] [20_self_test.md](D:/Antigravity_S6E11/reports/deep_dive_models/20_self_test.md)
- [Từ repo] [99_full_verification_log.md](D:/Antigravity_S6E11/reports/deep_dive_models/99_full_verification_log.md)
- [Từ repo] [99_verification_log.md](D:/Antigravity_S6E11/reports/deep_dive_models/99_verification_log.md)
- [Từ repo] [evidence/full_course/course_verification.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/course_verification.json)
- [Từ repo] [evidence/full_course/lab01_glm_te_splines_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lab01_glm_te_splines_stdout.txt)
- [Từ repo] [evidence/full_course/lab02_boosting_histogram_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lab02_boosting_histogram_stdout.txt)
- [Từ repo] [evidence/full_course/lab03_symmetric_tree_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lab03_symmetric_tree_stdout.txt)
- [Từ repo] [evidence/full_course/lab04_meta_calibration_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lab04_meta_calibration_stdout.txt)
- [Từ repo] [evidence/full_course/lab05_selector_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lab05_selector_stdout.txt)
- [Từ repo] [evidence/full_course/lesson_lab_stdout.txt](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lesson_lab_stdout.txt)
- [Từ repo] [evidence/full_course/lesson_numbers.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/lesson_numbers.json)
- [Từ repo] [evidence/full_course/protected_before.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/protected_before.json)
- [Từ repo] [evidence/full_course/real_examples.json](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/real_examples.json)
- [Từ repo] [evidence/full_course/smoke_oof_8rows.csv](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/smoke_oof_8rows.csv)
- [Từ repo] [evidence/full_course/smoke_test_member_trace.csv](D:/Antigravity_S6E11/reports/deep_dive_models/evidence/full_course/smoke_test_member_trace.csv)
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
- [Từ repo] [labs/build_course.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/build_course.py)
- [Từ repo] [labs/course_math.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/course_math.py)
- [Từ repo] [labs/inspect_sources.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/inspect_sources.py)
- [Từ repo] [labs/lab01_glm_te_splines.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/lab01_glm_te_splines.py)
- [Từ repo] [labs/lab02_boosting_histogram.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/lab02_boosting_histogram.py)
- [Từ repo] [labs/lab03_symmetric_tree.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/lab03_symmetric_tree.py)
- [Từ repo] [labs/lab04_meta_calibration.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/lab04_meta_calibration.py)
- [Từ repo] [labs/lab05_selector.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/lab05_selector.py)
- [Từ repo] [labs/read_real_examples.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/read_real_examples.py)
- [Từ repo] [labs/run_lesson_labs.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/run_lesson_labs.py)
- [Từ repo] [labs/verify_and_package_course.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/verify_and_package_course.py)
- [Từ repo] [labs/verify_inventory.py](D:/Antigravity_S6E11/reports/deep_dive_models/labs/verify_inventory.py)
- [Từ repo] [README.md](D:/Antigravity_S6E11/reports/deep_dive_models/README.md)
- [Từ repo] [Gói ZIP](D:/Antigravity_S6E11/reports/deep_dive_models.zip)
