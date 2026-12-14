# 99. Kiểm chứng giáo trình hoàn chỉnh

**[Từ repo]** Phần tiếp tục ngày13/12/2026. Giữ nguyên log bước1; log này dành cho giáo trình/bài tính mới. PASS chỉ dành phép kiểm đã thực hiện, không chứng nhận thuật toán FULL hoặc validation toàn pipeline không leakage.

Mục lục: [Nguồn](#sources) · [Bài tính/lab](#labs) · [Nội dung](#content) · [Giới hạn](#limits) · [Tái lập](#commands). [Lộ trình](00_START_READING.md).

<a id="sources"></a>
## Khẳng định quan trọng và nguồn

**[Từ repo]** Đã đọc lại nguồn và đối chiếu 45 khẳng định trong process kiểm hiện tại; thêm kiểm source excerpt trích nguyên văn. Bộ source/assertions từ bước1 được tái dùng, không chạy lại notebook tham chiếu. Các file đã có và nguồn được bảo vệ bằng SHA trước/sau.

| STT | [Từ repo] Khẳng định | Nguồn | Kết quả |
| --- | --- | --- | --- |
| 1 | V1 khai báo 5 outer folds | `V1_Frozen_original.ipynb`,cell3,dòng39; [bản đọc](evidence/source_views/V1_code.py#L40) | PASS source |
| 2 | V1 khóa seed chia outer folds bằng 42 | `V1_Frozen_original.ipynb`,cell3,dòng38; [bản đọc](evidence/source_views/V1_code.py#L39) | PASS source |
| 3 | V1 XGBoost dùng ba seed 7, 42, 2026 | `V1_Frozen_original.ipynb`,cell3,dòng42; [bản đọc](evidence/source_views/V1_code.py#L43) | PASS source |
| 4 | GLM V1 dùng TargetEncoder sklearn smooth=50, cv=5 | `V1_Frozen_original.ipynb`,cell13,dòng65; [bản đọc](evidence/source_views/V1_code.py#L394) | PASS source |
| 5 | GLM V1 dùng LogisticRegression C=1, max_iter=500 | `V1_Frozen_original.ipynb`,cell13,dòng126; [bản đọc](evidence/source_views/V1_code.py#L455) | PASS source |
| 6 | Spline V1 được fit trước CV trên merchant risk của train+test | `V1_Frozen_original.ipynb`,cell7,dòng77; [bản đọc](evidence/source_views/V1_code.py#L223) | PASS source |
| 7 | LightGBM V1 đặt số lá theo 2 mũ depth | `V1_Frozen_original.ipynb`,cell15,dòng45; [bản đọc](evidence/source_views/V1_code.py#L519) | PASS source |
| 8 | XGBoost V1 bỏ 10% outer train theo seed khi fit | `V1_Frozen_original.ipynb`,cell17,dòng58; [bản đọc](evidence/source_views/V1_code.py#L606) | PASS source |
| 9 | XGBoost V1 xuất margin để lấy trung bình | `V1_Frozen_original.ipynb`,cell17,dòng74; [bản đọc](evidence/source_views/V1_code.py#L622) | PASS source |
| 10 | V1 có trọng số rank blend 45/35/20 | `V1_Frozen_original.ipynb`,cell21,dòng15; [bản đọc](evidence/source_views/V1_code.py#L680) | PASS source |
| 11 | V1 dùng gate bootstrap để chọn tri-model hoặc fallback 50/50 | `V1_Frozen_original.ipynb`,cell23,dòng5; [bản đọc](evidence/source_views/V1_code.py#L723) | PASS source |
| 12 | Output V1 là blend percentile rank | `V1_Frozen_original.ipynb`,cell25,dòng5; [bản đọc](evidence/source_views/V1_code.py#L742) | PASS source |
| 13 | Thành viên A3 V3 gọi recipe A1 với C=1 | `V3_Research_archived_as_V2_original.ipynb`,cell10,dòng254; [bản đọc](evidence/source_views/V3_code.py#L732) | PASS source |
| 14 | A4 V3 gọi recipe A4 với C=0,5 | `V3_Research_archived_as_V2_original.ipynb`,cell10,dòng255; [bản đọc](evidence/source_views/V3_code.py#L733) | PASS source |
| 15 | GLM V3 có spline cubic uniform 10 knots | `V3_Research_archived_as_V2_original.ipynb`,cell10,dòng145; [bản đọc](evidence/source_views/V3_code.py#L623) | PASS source |
| 16 | GLM V3 có spline cubic quantile 7 knots | `V3_Research_archived_as_V2_original.ipynb`,cell10,dòng149; [bản đọc](evidence/source_views/V3_code.py#L627) | PASS source |
| 17 | Margin train V3 được dựng qua inner folds | `V3_Research_archived_as_V2_original.ipynb`,cell10,dòng231; [bản đọc](evidence/source_views/V3_code.py#L709) | PASS source |
| 18 | B2 V3 là LightGBM 3 lá, 2800 vòng | `V3_Research_archived_as_V2_original.ipynb`,cell12,dòng143; [bản đọc](evidence/source_views/V3_code.py#L882) | PASS source |
| 19 | B3 V3 là LightGBM 4 lá, 2200 vòng | `V3_Research_archived_as_V2_original.ipynb`,cell12,dòng148; [bản đọc](evidence/source_views/V3_code.py#L887) | PASS source |
| 20 | B5 V3 dùng tập con seed của B6 | `V3_Research_archived_as_V2_original.ipynb`,cell12,dòng131; [bản đọc](evidence/source_views/V3_code.py#L870) | PASS source |
| 21 | LightGBM offset cộng lại GLM margin khi dự đoán | `V3_Research_archived_as_V2_original.ipynb`,cell12,dòng124; [bản đọc](evidence/source_views/V3_code.py#L863) | PASS source |
| 22 | C0 V3 là XGBoost lossguide tối đa 3 lá | `V3_Research_archived_as_V2_original.ipynb`,cell14,dòng14; [bản đọc](evidence/source_views/V3_code.py#L907) | PASS source |
| 23 | C2 V3 truyền GLM margin vào DMatrix | `V3_Research_archived_as_V2_original.ipynb`,cell14,dòng76; [bản đọc](evidence/source_views/V3_code.py#L969) | PASS source |
| 24 | D1 V3 là CatBoost depth 3, lr 0,03 | `V3_Research_archived_as_V2_original.ipynb`,cell16,dòng40; [bản đọc](evidence/source_views/V3_code.py#L1036) | PASS source |
| 25 | D2 V3 truyền GLM baseline qua Pool | `V3_Research_archived_as_V2_original.ipynb`,cell16,dòng79; [bản đọc](evidence/source_views/V3_code.py#L1075) | PASS source |
| 26 | Simplex V3 dùng optimizer SLSQP của SciPy | `V3_Research_archived_as_V2_original.ipynb`,cell18,dòng41; [bản đọc](evidence/source_views/V3_code.py#L1142) | PASS source |
| 27 | Fit simplex V3 còn tối ưu scale a và intercept b | `V3_Research_archived_as_V2_original.ipynb`,cell18,dòng30; [bản đọc](evidence/source_views/V3_code.py#L1131) | PASS source |
| 28 | Hàm simplex V3 chỉ trả lại vector trọng số | `V3_Research_archived_as_V2_original.ipynb`,cell18,dòng43; [bản đọc](evidence/source_views/V3_code.py#L1144) | PASS source |
| 29 | V3 chọn cách ensemble theo OOF đã tính | `V3_Research_archived_as_V2_original.ipynb`,cell18,dòng92; [bản đọc](evidence/source_views/V3_code.py#L1193) | PASS source |
| 30 | Platt V3 là logistic regression một đầu vào C=10 | `V3_Research_archived_as_V2_original.ipynb`,cell20,dòng6; [bản đọc](evidence/source_views/V3_code.py#L1270) | PASS source |
| 31 | V3 yêu cầu slope calibration dương | `V3_Research_archived_as_V2_original.ipynb`,cell20,dòng10; [bản đọc](evidence/source_views/V3_code.py#L1274) | PASS source |
| 32 | Notebook V5.1 mặc định chạy TASK refit | `V5_01_Full_Refit.ipynb`,cell4,dòng1; [bản đọc](evidence/source_views/V51_code.py#L2) | PASS source |
| 33 | Meta V5.1 đổi riêng B2/B3 từ probability sang logit | `V5_01_Full_Refit.ipynb`,cell6,dòng182; [bản đọc](evidence/source_views/V51_code.py#L219) | PASS source |
| 34 | Meta V5.1 fit weights từ OOF V3 | `V5_01_Full_Refit.ipynb`,cell6,dòng190; [bản đọc](evidence/source_views/V51_code.py#L227) | PASS source |
| 35 | V5.1 dùng cùng dạng Platt calibration | `V5_01_Full_Refit.ipynb`,cell6,dòng195; [bản đọc](evidence/source_views/V51_code.py#L232) | PASS source |
| 36 | Margin full V5.1 dùng hai inner seeds khi FULL | `V5_01_Full_Refit.ipynb`,cell11,dòng13; [bản đọc](evidence/source_views/V51_code.py#L619) | PASS source |
| 37 | Số vòng V5.1 bằng round của 1,10 nhân median pilot | `V5_01_Full_Refit.ipynb`,cell13,dòng6; [bản đọc](evidence/source_views/V51_code.py#L773) | PASS source |
| 38 | V5.1 tái dùng prediction B6 để dựng B5 | `V5_01_Full_Refit.ipynb`,cell13,dòng21; [bản đọc](evidence/source_views/V51_code.py#L788) | PASS source |
| 39 | V5.1 giữ nguyên OOF V3 và thay phần test bằng full refit | `V5_01_Full_Refit.ipynb`,cell13,dòng23; [bản đọc](evidence/source_views/V51_code.py#L790) | PASS source |
| 40 | Nhánh refit V5.1 return trước all_variants | `V5_01_Full_Refit.ipynb`,cell16,dòng34; [bản đọc](evidence/source_views/V51_code.py#L845) | PASS source |
| 41 | D3 thực sự là HistGradientBoosting sklearn, không phải EBM interpret | `exp_d_cat_ebm.py`,dòng262; [bản đọc](evidence/source_views/exp_d_cat_ebm.py#L262) | PASS source |
| 42 | V3 research có logistic stacking thay thế simplex | `exp_e_ensemble.py`,dòng180; [bản đọc](evidence/source_views/exp_e_ensemble.py#L180) | PASS source |
| 43 | V3 research có greedy hill climbing trọng số | `exp_e_ensemble.py`,dòng73; [bản đọc](evidence/source_views/exp_e_ensemble.py#L73) | PASS source |
| 44 | V3 research có Gaussian rank transform | `exp_e_ensemble.py`,dòng64; [bản đọc](evidence/source_views/exp_e_ensemble.py#L64) | PASS source |
| 45 | Pruning research cho phép loại thành viên nếu delta ít nhất -3e-6 | `exp_e_ensemble.py`,dòng300; [bản đọc](evidence/source_views/exp_e_ensemble.py#L300) | PASS source |

<a id="labs"></a>
## Phép tính và lab thực sự đã chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Logistic gradient được kiểm bằng finite differences; leaf optimum bằng derivative của quadratic; histogram tổng hợp đúng; simplex feasible và các bước lưu không tăng objective; thay feature hai dòng apply không đổi mean/std hoặc các fit meta/calibration; Platt giữ rank. Đây là tính tay được code kiểm, không phải API tests của các thư viện gốc.

| Lab | Process mới | Thời gian giây |
| --- | --- | --- |
| [Từ repo] lab01_glm_te_splines.py | EXIT0 CPU | 0.195683 |
| [Từ repo] lab02_boosting_histogram.py | EXIT0 CPU | 0.198662 |
| [Từ repo] lab03_symmetric_tree.py | EXIT0 CPU | 0.190280 |
| [Từ repo] lab04_meta_calibration.py | EXIT0 CPU | 0.200549 |
| [Từ repo] lab05_selector.py | EXIT0 CPU | 0.202003 |

**[Từ repo]** Script read_real_examples.py đã chạy process riêng, đọc8dòng OOF thật và IDtest699960. Kiểm fixture ID/nhãn từ metadata CSV chính thức, SHA từng array lấy lát cắt, seed mapping và margin/probability đúng code. Không tính AUC trên8dòng,không fit meta trên chúng. [Dữ liệu](evidence/full_course/real_examples.json), [OOF nhỏ](evidence/full_course/smoke_oof_8rows.csv).

<a id="content"></a>
## Nội dung, liên kết và file

**[Từ repo]** 151 phép kiểm PASS trong JSON [course_verification.json](evidence/full_course/course_verification.json). Có11bài với13mục chuẩn,6bài có thêm đầu vào/simulation;40câu Q,10bài E,10câu W đều có đáp án cuối;11phiếu ôn;3sơ đồ Mermaid có shape;13đoạn Python trích nguyên văn. Link file/anchor được kiểm tự động; các tài liệu web API đã mở ở lượt biên soạn.

**[Từ repo]** Bộ đóng gói ghi ZIP rồi đọc lại CRC và từng entry so byte/hash với file trên đĩa. Lệnh chỉ trả EXIT0 sau các phép kiểm này; kết quả ZIP cuối được in ở stdout. Không sửa28file bàn giao trước;không sửa raw notebook/CSV/ZIP gốc.

<a id="limits"></a>
## Phần không chạy hoặc thiếu

**[Từ repo]** FULL LightGBM/XGBoost/CatBoost/sklearn/SciPy: NOT_RUN. Interpreter có NumPy/pandas cho đọc artifact; toy optimizer dùng thư viện chuẩn,khác lbfgs/SLSQP. Spline cubic hinge của toy không giả là B-spline matrix sklearn. Các điều kiện cây đối xứng toy được đặt sẵn;không tuyên bố đã chạy split search CatBoost.

**[Từ repo]** DOCX: SKIP vì không tìm thấy pandoc trên PATH;không cài thêm. Không có DOCX render hoặc file DOCX bị bỏ ngỏ.

**[Từ repo]** ⚠️ KHÔNG TÌM THẤY source legacy E0–E7 đóng gói;OOF riêng policy full-refit V5.1;đủ serialized transforms/coefficients/per-fold meta để tính độc lập tất cả intermediate của một dòng từ raw. Có final CSV và các base prediction đã lưu,không lấp khoảng trống bằng số giả. Không khẳng định private gain hoặc causal gain từng cơ chế.

<a id="commands"></a>
## Lệnh tái lập

**[Từ repo]** Các lệnh đã chạy trong process mới,CPU và dưới5phút mỗi lượt. Không dùng Kaggle API/CLI/browser. Không cài package.

```powershell
python -B -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py
& 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe' -B -X utf8 reports/deep_dive_models/labs/read_real_examples.py
python -B -X utf8 reports/deep_dive_models/labs/build_course.py
& 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe' -B -X utf8 reports/deep_dive_models/labs/verify_and_package_course.py
```

**[Từ repo]** Hai lỗi công cụ đọc nguồn ở bước1 được lưu nguyên trong log cũ. Phần tiếp tục chỉ ghi PASS khi lệnh hoàn tất; nếu có sửa văn bản hoặc validator, chạy lại builder và verification cho phiên bản đóng gói hiện tại.
