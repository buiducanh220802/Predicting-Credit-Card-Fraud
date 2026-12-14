# Kiểm chứng cho bước 1 — kiểm kê mô hình

**[Từ repo]** Phạm vi hiện tại là bảng kiểm kê; các bài giảng, bài tính và bộ tự kiểm tra của bước 2–5 chưa được tạo. `PASS` dưới đây chỉ xác nhận đúng phép đọc/đối chiếu đã chạy, không xác nhận train FULL hoặc validation không leakage.

Mục lục: [Khẳng định code](#source-claims) · [Artifact và smoke](#artifact-smoke) · [Lệnh tái lập](#commands) · [Giới hạn](#limits). Đọc cùng [bảng kiểm kê](00_model_inventory.md) và [danh sách file](README.md).

**[Từ repo]** Quy ước cell: bắt đầu từ 1, tính cả Markdown. Dòng tính trong source của cell. Bản `source_views` chỉ nối code với tiêu đề cell để mở và tìm kiếm; không chạy các bản này.

<a id="source-claims"></a>
## Khẳng định đối chiếu trực tiếp với code

| STT | Khẳng định | Nguồn gốc và liên kết đến bản code có số dòng | Kiểm tra |
| ---: | --- | --- | --- |
| 1 | [Từ repo] V1 khai báo 5 outer folds | `V1_Frozen_original.ipynb`, cell 3, dòng 39; [bản đọc](evidence/source_views/V1_code.py#L40) | PASS — source |
| 2 | [Từ repo] V1 khóa seed chia outer folds bằng 42 | `V1_Frozen_original.ipynb`, cell 3, dòng 38; [bản đọc](evidence/source_views/V1_code.py#L39) | PASS — source |
| 3 | [Từ repo] V1 XGBoost dùng ba seed 7, 42, 2026 | `V1_Frozen_original.ipynb`, cell 3, dòng 42; [bản đọc](evidence/source_views/V1_code.py#L43) | PASS — source |
| 4 | [Từ repo] GLM V1 dùng TargetEncoder sklearn smooth=50, cv=5 | `V1_Frozen_original.ipynb`, cell 13, dòng 65; [bản đọc](evidence/source_views/V1_code.py#L394) | PASS — source |
| 5 | [Từ repo] GLM V1 dùng LogisticRegression C=1, max_iter=500 | `V1_Frozen_original.ipynb`, cell 13, dòng 126; [bản đọc](evidence/source_views/V1_code.py#L455) | PASS — source |
| 6 | [Từ repo] Spline V1 được fit trước CV trên merchant risk của train+test | `V1_Frozen_original.ipynb`, cell 7, dòng 77; [bản đọc](evidence/source_views/V1_code.py#L223) | PASS — source |
| 7 | [Từ repo] LightGBM V1 đặt số lá theo 2 mũ depth | `V1_Frozen_original.ipynb`, cell 15, dòng 45; [bản đọc](evidence/source_views/V1_code.py#L519) | PASS — source |
| 8 | [Từ repo] XGBoost V1 bỏ 10% outer train theo seed khi fit | `V1_Frozen_original.ipynb`, cell 17, dòng 58; [bản đọc](evidence/source_views/V1_code.py#L606) | PASS — source |
| 9 | [Từ repo] XGBoost V1 xuất margin để lấy trung bình | `V1_Frozen_original.ipynb`, cell 17, dòng 74; [bản đọc](evidence/source_views/V1_code.py#L622) | PASS — source |
| 10 | [Từ repo] V1 có trọng số rank blend 45/35/20 | `V1_Frozen_original.ipynb`, cell 21, dòng 15; [bản đọc](evidence/source_views/V1_code.py#L680) | PASS — source |
| 11 | [Từ repo] V1 dùng gate bootstrap để chọn tri-model hoặc fallback 50/50 | `V1_Frozen_original.ipynb`, cell 23, dòng 5; [bản đọc](evidence/source_views/V1_code.py#L723) | PASS — source |
| 12 | [Từ repo] Output V1 là blend percentile rank | `V1_Frozen_original.ipynb`, cell 25, dòng 5; [bản đọc](evidence/source_views/V1_code.py#L742) | PASS — source |
| 13 | [Từ repo] Thành viên A3 V3 gọi recipe A1 với C=1 | `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 254; [bản đọc](evidence/source_views/V3_code.py#L732) | PASS — source |
| 14 | [Từ repo] A4 V3 gọi recipe A4 với C=0,5 | `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 255; [bản đọc](evidence/source_views/V3_code.py#L733) | PASS — source |
| 15 | [Từ repo] GLM V3 có spline cubic uniform 10 knots | `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 145; [bản đọc](evidence/source_views/V3_code.py#L623) | PASS — source |
| 16 | [Từ repo] GLM V3 có spline cubic quantile 7 knots | `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 149; [bản đọc](evidence/source_views/V3_code.py#L627) | PASS — source |
| 17 | [Từ repo] Margin train V3 được dựng qua inner folds | `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 231; [bản đọc](evidence/source_views/V3_code.py#L709) | PASS — source |
| 18 | [Từ repo] B2 V3 là LightGBM 3 lá, 2800 vòng | `V3_Research_archived_as_V2_original.ipynb`, cell 12, dòng 143; [bản đọc](evidence/source_views/V3_code.py#L882) | PASS — source |
| 19 | [Từ repo] B3 V3 là LightGBM 4 lá, 2200 vòng | `V3_Research_archived_as_V2_original.ipynb`, cell 12, dòng 148; [bản đọc](evidence/source_views/V3_code.py#L887) | PASS — source |
| 20 | [Từ repo] B5 V3 dùng tập con seed của B6 | `V3_Research_archived_as_V2_original.ipynb`, cell 12, dòng 131; [bản đọc](evidence/source_views/V3_code.py#L870) | PASS — source |
| 21 | [Từ repo] LightGBM offset cộng lại GLM margin khi dự đoán | `V3_Research_archived_as_V2_original.ipynb`, cell 12, dòng 124; [bản đọc](evidence/source_views/V3_code.py#L863) | PASS — source |
| 22 | [Từ repo] C0 V3 là XGBoost lossguide tối đa 3 lá | `V3_Research_archived_as_V2_original.ipynb`, cell 14, dòng 14; [bản đọc](evidence/source_views/V3_code.py#L907) | PASS — source |
| 23 | [Từ repo] C2 V3 truyền GLM margin vào DMatrix | `V3_Research_archived_as_V2_original.ipynb`, cell 14, dòng 76; [bản đọc](evidence/source_views/V3_code.py#L969) | PASS — source |
| 24 | [Từ repo] D1 V3 là CatBoost depth 3, lr 0,03 | `V3_Research_archived_as_V2_original.ipynb`, cell 16, dòng 40; [bản đọc](evidence/source_views/V3_code.py#L1036) | PASS — source |
| 25 | [Từ repo] D2 V3 truyền GLM baseline qua Pool | `V3_Research_archived_as_V2_original.ipynb`, cell 16, dòng 79; [bản đọc](evidence/source_views/V3_code.py#L1075) | PASS — source |
| 26 | [Từ repo] Simplex V3 dùng optimizer SLSQP của SciPy | `V3_Research_archived_as_V2_original.ipynb`, cell 18, dòng 41; [bản đọc](evidence/source_views/V3_code.py#L1142) | PASS — source |
| 27 | [Từ repo] Fit simplex V3 còn tối ưu scale a và intercept b | `V3_Research_archived_as_V2_original.ipynb`, cell 18, dòng 30; [bản đọc](evidence/source_views/V3_code.py#L1131) | PASS — source |
| 28 | [Từ repo] Hàm simplex V3 chỉ trả lại vector trọng số | `V3_Research_archived_as_V2_original.ipynb`, cell 18, dòng 43; [bản đọc](evidence/source_views/V3_code.py#L1144) | PASS — source |
| 29 | [Từ repo] V3 chọn cách ensemble theo OOF đã tính | `V3_Research_archived_as_V2_original.ipynb`, cell 18, dòng 92; [bản đọc](evidence/source_views/V3_code.py#L1193) | PASS — source |
| 30 | [Từ repo] Platt V3 là logistic regression một đầu vào C=10 | `V3_Research_archived_as_V2_original.ipynb`, cell 20, dòng 6; [bản đọc](evidence/source_views/V3_code.py#L1270) | PASS — source |
| 31 | [Từ repo] V3 yêu cầu slope calibration dương | `V3_Research_archived_as_V2_original.ipynb`, cell 20, dòng 10; [bản đọc](evidence/source_views/V3_code.py#L1274) | PASS — source |
| 32 | [Từ repo] Notebook V5.1 mặc định chạy TASK refit | `V5_01_Full_Refit.ipynb`, cell 4, dòng 1; [bản đọc](evidence/source_views/V51_code.py#L2) | PASS — source |
| 33 | [Từ repo] Meta V5.1 đổi riêng B2/B3 từ probability sang logit | `V5_01_Full_Refit.ipynb`, cell 6, dòng 182; [bản đọc](evidence/source_views/V51_code.py#L219) | PASS — source |
| 34 | [Từ repo] Meta V5.1 fit weights từ OOF V3 | `V5_01_Full_Refit.ipynb`, cell 6, dòng 190; [bản đọc](evidence/source_views/V51_code.py#L227) | PASS — source |
| 35 | [Từ repo] V5.1 dùng cùng dạng Platt calibration | `V5_01_Full_Refit.ipynb`, cell 6, dòng 195; [bản đọc](evidence/source_views/V51_code.py#L232) | PASS — source |
| 36 | [Từ repo] Margin full V5.1 dùng hai inner seeds khi FULL | `V5_01_Full_Refit.ipynb`, cell 11, dòng 13; [bản đọc](evidence/source_views/V51_code.py#L619) | PASS — source |
| 37 | [Từ repo] Số vòng V5.1 bằng round của 1,10 nhân median pilot | `V5_01_Full_Refit.ipynb`, cell 13, dòng 6; [bản đọc](evidence/source_views/V51_code.py#L773) | PASS — source |
| 38 | [Từ repo] V5.1 tái dùng prediction B6 để dựng B5 | `V5_01_Full_Refit.ipynb`, cell 13, dòng 21; [bản đọc](evidence/source_views/V51_code.py#L788) | PASS — source |
| 39 | [Từ repo] V5.1 giữ nguyên OOF V3 và thay phần test bằng full refit | `V5_01_Full_Refit.ipynb`, cell 13, dòng 23; [bản đọc](evidence/source_views/V51_code.py#L790) | PASS — source |
| 40 | [Từ repo] Nhánh refit V5.1 return trước all_variants | `V5_01_Full_Refit.ipynb`, cell 16, dòng 34; [bản đọc](evidence/source_views/V51_code.py#L845) | PASS — source |
| 41 | [Từ repo] D3 thực sự là HistGradientBoosting sklearn, không phải EBM interpret | `exp_d_cat_ebm.py`, dòng 262; [bản đọc](evidence/source_views/exp_d_cat_ebm.py#L262) | PASS — source |
| 42 | [Từ repo] V3 research có logistic stacking thay thế simplex | `exp_e_ensemble.py`, dòng 180; [bản đọc](evidence/source_views/exp_e_ensemble.py#L180) | PASS — source |
| 43 | [Từ repo] V3 research có greedy hill climbing trọng số | `exp_e_ensemble.py`, dòng 73; [bản đọc](evidence/source_views/exp_e_ensemble.py#L73) | PASS — source |
| 44 | [Từ repo] V3 research có Gaussian rank transform | `exp_e_ensemble.py`, dòng 64; [bản đọc](evidence/source_views/exp_e_ensemble.py#L64) | PASS — source |
| 45 | [Từ repo] Pruning research cho phép loại thành viên nếu delta ít nhất -3e-6 | `exp_e_ensemble.py`, dòng 300; [bản đọc](evidence/source_views/exp_e_ensemble.py#L300) | PASS — source |

<a id="artifact-smoke"></a>
## Kiểm tra artifact và baseline smoke thực sự đã chạy

**[Từ repo]** Process audit kết thúc EXIT0; 147 phép kiểm PASS, gồm 45 khẳng định code. File máy đọc được: [inventory_audit.json](evidence/inventory_audit.json). Tổng thời gian script: 3.483 giây.

**[Từ repo]** Đối chiếu đúng 21 file frozen bank theo SHA manifest; 20 vector OOF/test có shape lần lượt 699.960/299.984, finite; bốn vector B2/B3 ở [0,1]. Margin bank có đủ 15 array cho 5 folds. Chỉ đọc artifact, không fit meta và không tính lại ROC-AUC.

**[Từ repo]** Research V3 và release V2 có submission trùng byte. CSV V1/V3/V5.1 đều có 299.984 ID duy nhất, đúng thứ tự/tập ID của sample_submission và hai cột id,is_fraud, finite, trong [0,1]. Hai SHA pin A/V5.1 được xác nhận. CSV V1 là rank score theo code; kiểm tra khoảng [0,1] không biến nó thành xác suất đã hiệu chuẩn.

**[Từ repo]** Notebook00 chạy trên bản sao nguyên byte bằng runner nguyên byte trong process mới; CPU, 512 ID test thật, không train; 1.385 giây gồm sao chép/đọc lại. Cả ba CSV smoke đã đọc lại và kiểm schema/ID/thứ tự/finite/range/công thức. Max sai số logit blend: 5.5511151231257827e-17. Fixture V5.1 bị xáo thứ tự thật. [stdout](evidence/smoke/smoke_stdout.txt).

**[Từ repo]** Tất cả bản sao tạm và output của lượt này nằm trong reports/deep_dive_models/. Không sửa notebook, CSV, ZIP hoặc report cũ. Trước/sau các nguồn được bảo vệ khớp SHA. Workspace tạm của smoke được tự dọn; chỉ giữ log và output CSV.

<a id="commands"></a>
## Lệnh tái lập

**[Từ repo]** Hai lệnh dưới đây là lệnh đã chạy, mỗi lệnh là process mới. Python mặc định C:/Python314 không có NumPy/pandas; script audit dùng Python đi kèm Codex có sẵn hai package này. Không cài package.

```powershell
python -X utf8 reports/deep_dive_models/labs/inspect_sources.py
& 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe' -X utf8 reports/deep_dive_models/labs/verify_inventory.py
```

<a id="limits"></a>
## Phần chưa chạy / thiếu dữ liệu

**[Từ repo]** Không chạy notebook tham chiếu, model training, optimizer simplex, calibration hoặc bootstrap mới; không tạo OOF mới. Không gọi Kaggle CLI/API/browser. Không có runs/; lịch sử đọc từ ZIP, outputs/ và reports/. Không dùng smoke AUC để chọn mô hình.

**[Từ repo]** ⚠️ KHÔNG TÌM THẤY source gốc các nhánh legacy E0–E7 trong research_v3.zip; E3.2/E4.3/E5.1e/E6/E7 chỉ được xác nhận ở cấp tài liệu audit. ⚠️ KHÔNG TÌM THẤY OOF riêng của policy V5.1 full refit trong V5.1.zip. Chi tiết và phân biệt phạm vi tại [00_model_inventory.md](00_model_inventory.md).

**[Từ repo]** Lần chạy đầu inspect_sources.py lỗi tên encoding `utf8-sig`; đã sửa thành `utf-8-sig` và chạy lại process mới EXIT0. Chỉ lần thành công được ghi PASS. Đây là lỗi công cụ đọc nguồn mới, không phải lỗi notebook gốc.
