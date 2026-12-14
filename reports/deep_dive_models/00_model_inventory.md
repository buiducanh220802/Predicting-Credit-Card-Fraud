# Kiểm kê mô hình trên luồng V1 → V3 → V5.1

**[Từ repo]** Ngày đối chiếu: 13/12/2026. Đây là bàn giao **bước 1** của tệp yêu cầu [Prompt_Codex_Deep_Dive_Models_V1_V3_V51.md](C:/Users/ADMIN/Downloads/Prompt_Codex_Deep_Dive_Models_V1_V3_V51.md), phần “Quy trình”: “Dừng lại, báo tôi danh sách này…”. Chưa viết các bài giảng bước 2, pipeline chi tiết bước 3 hoặc bộ tự kiểm tra bước 4. Nguồn định danh là [luồng chuẩn đã xác minh](../V1_V3_V51_Canonical_Flow_20261213.md), đặc biệt §2–8.

**[Từ repo]** Kết quả kiểm kê: V1 có ba họ mô hình nền; V3 nghiên cứu có **17 biến thể nền đã ghi log**, giữ **10 thành viên thuộc bốn họ**: hồi quy logistic, LightGBM, XGBoost và CatBoost. V5.1 refit đúng 10 thành viên đó. Ngoài các mô hình nền còn có encoder, cách trộn, mô hình meta, calibration và bộ chọn; chúng được liệt kê riêng vì vai trò khác nhau. Nguồn: V1 cell 13/15/17; V3 cell 18 dòng 5–16; V5.1 cell 4 dòng 34; `experiments.jsonl` dòng 1–18.

Mục lục: [Quy ước và thuật ngữ](#quy-uoc) · [Nguồn](#nguon) · [V1](#v1) · [10 thành viên V3/V5.1](#final10) · [Biến thể nghiên cứu](#research) · [Các cơ chế học và ghép](#mechanisms) · [Kế thừa](#lineage) · [Legacy](#legacy) · [Mâu thuẫn và dữ liệu thiếu](#gaps) · [Kiểm chứng và điểm dừng](#verification).

<a id="quy-uoc"></a>
## 1. Quy ước và thuật ngữ cần cho bảng

**[Từ repo]** Số cell trong tài liệu này **bắt đầu từ 1 và tính cả cell Markdown**. “Dòng” là dòng trong source của chính cell đó. Ví dụ cell 13 V1 ở đây là cell có index 12 trong JSON notebook. Một số báo cáo cũ dùng index từ 0; chênh một đơn vị không phải khác notebook. [source_manifest.json](evidence/source_manifest.json) ghi cả hai cách đánh số và vị trí trong các bản code dễ đọc.

**[Kiến thức nền]** Mô hình nền (base model) học từ đặc trưng của giao dịch. Đặc trưng (feature) là cột đầu vào. Mô hình meta (meta-model) học từ điểm dự đoán của các mô hình nền. Bộ chọn (selector) quyết định giữ mô hình hoặc cách trộn nào. Encoder biến giá trị đầu vào thành cột số; encoder dùng nhãn cũng là một phép học cần kiểm soát phạm vi fit.

**[Kiến thức nền]** Hồi quy logistic (logistic regression) học điểm tuyến tính `z = b + Σ β_j x_j`, rồi đổi thành `p = sigmoid(z) = 1/(1+exp(-z))`. Công thức này nghĩa là cộng các đóng góp trên thang điểm `z`, sau đó đổi điểm thành số trong khoảng 0–1. `z` gọi là margin; khi `p` có nghĩa xác suất thì `z = logit(p) = log(p/(1-p))`, tức log của tỷ lệ có sự kiện so với không có sự kiện. Trong repo, GLM là generalized linear model, cụ thể là hồi quy logistic trên các cột đã biến đổi.

**[Kiến thức nền]** Gradient boosted decision trees (GBDT) là chuỗi cây quyết định học nối tiếp, mỗi cây sửa sai của chuỗi trước. LightGBM, XGBoost và CatBoost là ba thư viện triển khai họ mô hình này; không phải ba cách gọi cùng một model đã fit. Residual/offset boosting dùng một điểm nền cố định rồi học phần điều chỉnh. “Residual” trong bảng là phần sửa trên margin, không có nghĩa lấy `y − p` rồi dùng làm nhãn nhị phân mới.

**[Kiến thức nền]** Fold là một phần dữ liệu dùng trong kiểm định chéo (cross-validation, CV). OOF (out-of-fold) là dự đoán của mỗi dòng train từ mô hình không fit trên dòng đó. Seed là số khởi tạo bộ sinh ngẫu nhiên. Seed averaging là trung bình dự đoán qua các seed; fold averaging là trung bình dự đoán test qua các mô hình CV. Full refit là fit mô hình cuối trên toàn bộ train. Các khái niệm này không đồng nhất.

**[Kiến thức nền]** Target encoding (TE) thay một nhóm bằng rủi ro ước lượng từ nhãn của các dòng được phép học; smoothing kéo ước lượng nhóm ít dữ liệu về tỷ lệ chung. Spline tạo các cột cơ sở để hồi quy tuyến tính biểu diễn đường cong; knot là vị trí nối các đoạn. One-hot encoding (OHE) tạo cột chỉ báo từng giá trị phân loại. Chuẩn hóa (standardization) đưa cột về thang `(x − mean)/std`; công thức này nghĩa là đo khoảng cách tới trung bình theo đơn vị độ lệch chuẩn.

**[Kiến thức nền]** Rank percentile là thứ hạng chia số dòng. Ensemble là phối nhiều dự đoán. Simplex là tập trọng số không âm, tổng bằng một. Calibration là học phép đổi score sang thang xác suất. Hàm mất mát (loss) là đại lượng tối ưu khi fit; binary cross-entropy (BCE), còn gọi log loss, phạt dự đoán xác suất sai. ROC-AUC đo chất lượng xếp hạng giữa hai lớp; tối ưu log loss không trực tiếp tối ưu ROC-AUC. L2 là phạt tổng bình phương hệ số; `C` trong LogisticRegression điều khiển nghịch mức regularization. Early stopping dừng chuỗi cây theo kết quả validation; số vòng cây và số bước lặp của solver logistic là hai loại đại lượng khác nhau.

<a id="nguon"></a>
## 2. Nguồn gốc và mức bằng chứng

**[Từ repo]** Các ký hiệu V1/V3/V51 trong cột nguồn ở phần sau trỏ tới đúng notebook ở bảng này. Các bản `.py` trong `source_views` chỉ là bản đọc, không phải pipeline mới hoặc notebook đã chạy.

| Ký hiệu | Nguồn chính | Bản đọc và cách dùng |
| --- | --- | --- |
| [Từ repo] V1 | [V1_Frozen_original.ipynb](../../outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb) | [V1_code.py](evidence/source_views/V1_code.py). Đã khớp nguyên byte với `S6E11_Three_Submitted_Solutions_Archive.zip!final_release/V1/notebook.ipynb`. |
| [Từ repo] V3 | [V3_Research_archived_as_V2_original.ipynb](../../outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb) | [V3_code.py](evidence/source_views/V3_code.py). Khớp nguyên byte với `final_release/V2/notebook.ipynb`. Đây là V3 research, không phải một kiến trúc V2 trung gian khác. |
| [Từ repo] V51 | [V5_01_Full_Refit.ipynb](../../references/V5_01_Full_Refit.ipynb) | [V51_code.py](evidence/source_views/V51_code.py). `TASK='refit'`; code có các nhánh dùng chung nhưng phải theo đúng đường gọi đang chạy. |
| [Từ repo] Scripts V3 | `C:/Users/ADMIN/Downloads/research_v3.zip!research_v3/scripts/` | Chín script đã sao nguyên byte vào [source_views](evidence/source_views/); không import hoặc chạy chúng. Các bảng nghiên cứu dẫn tới script cụ thể. |
| [Từ repo] Log và bank V3 | `research_v3.zip!research_v3/logs/experiments.jsonl`, `checkpoints/v3_final_artifacts/` | [experiments.jsonl](evidence/source_views/experiments.jsonl), [manifest gốc](evidence/source_views/v3_manifest.json), [audit máy đọc được](evidence/inventory_audit.json). Có 20 vector OOF/test và một margin NPZ đúng SHA manifest. |
| [Từ repo] Output V5.1 | `version/Submit_V5/Output/V5.1.zip!s6e11_v5/full/` | Đã đọc `refit.json`, `rounds_5fold.csv`, `rounds_full.json`, năm `refit100_seed_*.npz` và CSV final; không giải nén hoặc sửa gói gốc. |
| [Từ repo] Legacy | [V3_REFERENCE_AUDIT_original.md](../../outputs/v3_to_v51_lineage_20261213/sources/V3_REFERENCE_AUDIT_original.md), §2; [RESEARCH_STATE](../../outputs/v3_to_v51_lineage_20261213/sources/V3_RESEARCH_STATE_original.md) | Đây là bằng chứng tài liệu. Không tự nâng một lời khẳng định “zero leakage” hoặc “statistical proof” của tác giả thành kết quả kiểm chứng mới. |

**[Từ repo]** Không có `runs/` trong workspace. Đã dùng lịch sử thật trong các ZIP, `outputs/v3_to_v51_lineage_20261213/`, `version/Submit_V5/Output/` và báo cáo hiện có. [V51_Model_Analysis](../V51_Model_Analysis_20261212.md) và [Canonical_Flow](../V1_V3_V51_Canonical_Flow_20261213.md) giúp tìm nguồn; khi mô tả thuật toán, ưu tiên code gốc và artifact hơn lời mô tả cũ.

<a id="v1"></a>
## 3. V1: ba mô hình nền, rank blend và bộ chọn

| Thành phần | Loại / thư viện | Vai trò và cấu hình thấy trong code | Đầu ra đưa sang bước sau | Nguồn |
| --- | --- | --- | --- | --- |
| [Từ repo] V1_GLM | Tuyến tính trên feature biến đổi; `sklearn.linear_model.LogisticRegression` | `C=1.0`, `max_iter=500`; tuyến tính, log1p, cờ, OHE, TE và spline merchant risk. | Probability; test lấy trung bình probability qua 5 folds. | V1 cell 13 dòng 41–133; [code](evidence/source_views/V1_code.py#L370). |
| [Từ repo] V1_LGB | Cây GBDT; `lightgbm.LGBMClassifier` | `max_depth=2`, `num_leaves=4`, 2.000 cây, `learning_rate=0.03`; raw + TE int/decimal/exact. | Probability; test trung bình qua folds. | V1 cell 3 dòng 43–46; cell 15 dòng 34–62; [code](evidence/source_views/V1_code.py#L508). |
| [Từ repo] V1_XGB_3seed | Cây GBDT; `xgboost.train` | `max_depth=2`, 3.000 vòng; ba seed `(7,42,2026)`; mỗi seed fit trên 90% outer train. Phần 10% bị bỏ không được truyền làm eval set hoặc early stopping. | Margin; trung bình qua seed/fold trước khi đổi sang rank. | V1 cell 17 dòng 22–86; [code](evidence/source_views/V1_code.py#L570). |
| [Từ repo] Rank blend V1 | Ensemble cố định; `scipy.stats.rankdata` | `0.45*rank(GLM)+0.35*rank(XGB)+0.20*rank(LGB)`; có đối chứng 50/50 GLM/LGB. | Điểm rank blend, không phải xác suất fraud đã calibration. | V1 cell 21 dòng 10–17; cell 25 dòng 5–12; [code](evidence/source_views/V1_code.py#L675). |
| [Từ repo] Bootstrap gate V1 | Bộ chọn; NumPy + ROC-AUC sklearn | Nếu lower bound bootstrap của tri-model >0 và `p<0.05`, dùng tri-model; nếu không thì fallback rank blend 50/50 GLM/LGB. Bootstrap FULL 500 lần. | Chọn công thức final; không train một base model mới. | V1 cell 21 dòng 25–48; cell 23 dòng 5–12; [code](evidence/source_views/V1_code.py#L690). |

**[Từ repo]** V1 dùng `StratifiedKFold(5, shuffle=True, random_state=42)` ở cell 11. GLM dùng ba encoder `TargetEncoder(smooth=50.0, cv=5)`, nhưng không truyền `random_state` cho các encoder này; outer seed 42 không đủ để nói mọi nguồn ngẫu nhiên của V1 đã khóa. Nguồn: V1 cell 13 dòng 64–78.

**[Từ repo]** Đã đọc lại CSV V1 gốc: 299.984 ID theo sample_submission, mean score `0.5000016667555603`. Con số này được tính từ CSV, không phải ROC-AUC. Công thức rank trong cell 25 mới là căn cứ để gọi đầu ra là rank score. Nguồn dữ liệu: archive `final_release/V1/submission.csv`; kiểm tra tại [inventory_audit.json](evidence/inventory_audit.json), `artifacts.V1_submission`.

<a id="final10"></a>
## 4. V3 và V5.1: đúng 10 cột thành viên cuối

**[Từ repo]** Cả hai bản dùng thứ tự `A3,A4,B2,B3,B5,B6,C0,C2,D1,D2`. Trong V3, danh sách đầy đủ nằm ở cell 18 dòng 5–16; V5.1 dùng `SHORT` ở cell 4 dòng 34. Đã đối chiếu thứ tự code với manifest và summary, không suy ra từ tên file. Cây nhận 69 cột theo `build_tree_design_df`; số cột GLM 209/248 dưới đây là số **đã ghi trong metadata lịch sử**, chưa tái dựng design matrix trong lượt này.

| Thành viên và họ | Loại / thư viện ở V3 → V5.1 | Vai trò, input, cấu hình nhận diện | Thang và seed | Thay đổi khi full refit | Nguồn code |
| --- | --- | --- | --- | --- | --- |
| [Từ repo] A3_GLM_Bag5 | Logistic; sklearn → sklearn | GLM trên spline + TE + feature khác; 209 cột theo metadata. Nhãn thành viên A3 nhưng recipe gọi `variant='A1', C=1.0`; còn cung cấp offset cho cây. | Margin, 5 seed. | Fit GLM trên toàn train cho test; tạo riêng margin train qua inner CV. Solver tối đa 600 bước, không có “rounds cây” cho A3. | V3 cell 10 dòng 138–183, 215–256; V51 cell 11 dòng 1–19, cell 13 dòng 8–9. [V3](evidence/source_views/V3_code.py#L616), [V51](evidence/source_views/V51_code.py#L607). |
| [Từ repo] A4_GLM_Lead2Slim_Bag5 | Logistic; sklearn → sklearn | GLM 248 cột theo metadata; recipe A4, `C=0.5`, thêm TE digit/tương tác; bỏ lưới OHE 2D của A2. | Margin, 5 seed. | Fit trên toàn train cho test, cùng recipe; solver tối đa 600 bước. | V3 cell 10 dòng 93–107, 254–255; V51 cell 13 dòng 13. [V3](evidence/source_views/V3_code.py#L571). |
| [Từ repo] B2_LGB_Leaves3_5Seed | GBDT; `LGBMClassifier` → `lightgbm.train` | Cây độc lập, 69 cột; depth 2, 3 lá, lr 0.03. | Probability, 5 seed; meta mới logit sau khi lấy trung bình. | 2.800 cây, fit toàn train. | V3 cell 12 dòng 62–87, 141–145; V51 cell 11 dòng 34–53. [V3](evidence/source_views/V3_code.py#L801), [V51](evidence/source_views/V51_code.py#L640). |
| [Từ repo] B3_LGB_Depth2_5Seed | GBDT; `LGBMClassifier` → `lightgbm.train` | Cây độc lập, depth 2, 4 lá, lr 0.03. | Probability, 5 seed. | 2.200 cây, fit toàn train. | V3 cell 12 dòng 146–149; V51 cell 11 dòng 38–42. [V3](evidence/source_views/V3_code.py#L885). |
| [Từ repo] B5_LGB_GLMBoost_3Seed | Cột ensemble của cây offset LightGBM | Trung bình ba seed thuộc cùng các fit của B6; 4 lá, lr 0.025. Không có một thuật toán fit B5 riêng trong notebook cuối. | Margin **đã cộng GLM offset**, seed `(7,42,2026)`. | Dùng ba prediction B6 của full refit; 376 cây mỗi fit offset theo `rounds_full.json`. | V3 cell 12 dòng 98–137; V51 cell 13 dòng 19–23. [V3](evidence/source_views/V3_code.py#L837), [V51](evidence/source_views/V51_code.py#L786). |
| [Từ repo] B6_LGB_GLMBoost_5Seed | GBDT offset; `lightgbm.train` | 69 cột + GLM `init_score`; depth 2, 4 lá, lr 0.025. Phải cộng margin apply vào residual prediction. | Margin tổng, 5 seed. | 376 cây, fit toàn train với margin train ngoài mẫu. | V3 cell 12 dòng 107–125; V51 cell 11 dòng 34–53. [V3](evidence/source_views/V3_code.py#L846). |
| [Từ repo] C0_XGB_Leaves3_5Seed | GBDT; `xgboost.train` → cùng API | Cây độc lập; `grow_policy='lossguide'`, `max_leaves=3`, `max_depth=0`, lr 0.03. `max_depth=0` là giá trị code thật; không thay thành depth 2 trong mô tả. | Margin, 5 seed. | Pilot của V5.1 chốt 2.543 vòng cho toàn train. | V3 cell 14 dòng 12–49; V51 cell 11 dòng 54–72, cell 13 dòng 4–6. [V3](evidence/source_views/V3_code.py#L905). |
| [Từ repo] C2_XGB_GLMBoost_5Seed | GBDT offset; `xgboost.train` | `DMatrix(base_margin=...)`, tối đa 5 lá, lr 0.025; prediction margin đã chứa base margin. | Margin tổng, 5 seed. | 844 vòng, fit toàn train. | V3 cell 14 dòng 75–90; V51 cell 11 dòng 56–72. [V3](evidence/source_views/V3_code.py#L968). |
| [Từ repo] D1_CatBoost_Sym_3Seed | GBDT; `CatBoostClassifier`, `Pool` | Cây độc lập; depth 3, lr 0.03, L2 10, `random_strength=1.5`, `one_hot_max_size=16`. | `RawFormulaVal` margin, 3 seed. | 3.611 vòng, fit toàn train; tiếp tục chỉ ba seed. | V3 cell 16 dòng 16–50; V51 cell 11 dòng 73–88. [V3](evidence/source_views/V3_code.py#L1012). |
| [Từ repo] D2_CatBoost_GLMBoost_5Seed | GBDT offset; `CatBoostClassifier`, `Pool` | GLM baseline trong `Pool`, depth 3, lr 0.025, L2 15. `RawFormulaVal` đã bao gồm baseline. | Margin tổng, 5 seed. | 1.178 vòng, fit toàn train. | V3 cell 16 dòng 75–92; V51 cell 11 dòng 73–88. [V3](evidence/source_views/V3_code.py#L1071). |

**[Từ repo]** Năm seed là `(7,42,101,777,2026)`; ba seed là `(7,42,2026)`. V3 khai báo chúng ở cell 3 dòng 93–96. V5.1 khai báo ở cell 4 dòng 26–27. Đã kiểm năm NPZ refit: A4/B2/B3/B6/C0/C2/D2 mỗi tên có năm array test; D1 có ba. A3 đi theo cache margin; B5 được dựng từ B6 nên không xuất thành khóa riêng trong mỗi cache seed. Nguồn: V51 cell 13 dòng 8–23 và các NPZ `refit100_seed_*.npz`.

**[Từ repo]** Các số vòng full trong bảng được đọc từ `rounds_full.json` và đã tính lại từ năm pilot theo `round(1.10*median)`. Đây là kiểm tra số học trên output đã lưu, không phải chạy lại pilot. B2/B3 dùng số cố định 2.800/2.200, không nằm trong công thức median pilot. [Kết quả kiểm tra](evidence/inventory_audit.json), `artifacts.full_rounds`.

**[Suy luận]** Khi dạy, nên gọi đây là “10 cột thành viên” thay vì gợi ý có 10 nguồn sai số độc lập. B5 là tập con seed của B6; các cây offset phụ thuộc GLM. Căn cứ của suy luận: những đường dùng chung trong V3 cell 10/12 và V51 cell 13 nêu trên.

<a id="research"></a>
## 5. Các biến thể trung gian V3 có code/log nhưng không vào final

**[Từ repo]** Bảy dòng dưới, cộng 10 thành viên ở phần 4, tạo thành **17 biến thể nền đã ghi trong experiments.jsonl**. Điểm là pooled OOF ROC-AUC được đọc từ log lịch sử, làm tròn bảy chữ số; không phải phép tính lại hoặc chọn mô hình mới của lượt này. Lý do loại dưới đây là quyết định/giải thích trong report gốc; nó không tự chứng minh quan hệ nhân quả.

| Biến thể | Loại và thư viện | Khác biệt cần học / trạng thái | OOF lịch sử | Nguồn định nghĩa; log |
| --- | --- | --- | ---: | --- |
| [Từ repo] A1_GLM_BaseInd | Logistic, sklearn | Recipe nền dual spline + TE độc lập theo key; `C=0.5`, một seed. Được thay bằng bagged A3, nhưng tên recipe A1 vẫn dùng bên trong A3. | 0.9504560 | [exp_a_glm.py](evidence/source_views/exp_a_glm.py#L372), dòng 192–273, 372–373; log dòng 1. Không có cell train A1 riêng trong notebook V3 phát hành. |
| [Từ repo] A2_GLM_Lead2Inter | Logistic, sklearn | Thêm leading digits, TE tương tác và OHE lưới 2D; metadata/report ghi 409 cột. Final dùng A4 slim, không dùng A2. | 0.9504059 | `exp_a_glm.py` dòng 228–244, 375–376; log dòng 2; FINAL_RESEARCH_REPORT §4.2. |
| [Từ repo] B0_LGB_E51e_Ctrl | GBDT, LightGBM | Đối chứng feature E5.1e, 65 cột theo report; chưa thêm lead2. Không phải thành viên final. | 0.9504233 | [exp_b_lgb.py](evidence/source_views/exp_b_lgb.py#L165), dòng 165–175; log dòng 4. |
| [Từ repo] B1_LGB_LeadCent | GBDT, LightGBM | Thêm lead2, cents và tổ hợp 6 cờ; 74 cột theo report. Feature được cắt về lead2 cho cây final. | 0.9503888 | `exp_b_lgb.py` dòng 174–205; log dòng 5; [winning_tree_fe_flags.json](evidence/source_views/winning_tree_fe_flags.json). |
| [Từ repo] B4_LGB_Depth3_3Seed | GBDT, LightGBM | Depth 3, 6 lá, 1.800 cây, ba seed; report ghi bị loại. | 0.9503099 | `exp_b_lgb.py` dòng 224–228; log dòng 8. |
| [Từ repo] C1_XGB_Lossguide_5Seed | GBDT, XGBoost | Lossguide 4 lá thay 3 lá của C0; bị loại khi pruning ensemble. | 0.9504216 | [exp_c_xgb.py](evidence/source_views/exp_c_xgb.py#L215), dòng 215–221; log dòng 13; FINAL_RESEARCH_REPORT §5.2. |
| [Từ repo] D3_HistGBDT_3Seed | GBDT histogram, `sklearn.ensemble.HistGradientBoostingClassifier` | 4 lá, depth 2, tối đa 1.500 vòng, ba seed; bị pruning. **Không phải ExplainableBoostingClassifier.** | 0.9501814 | [exp_d_cat_ebm.py](evidence/source_views/exp_d_cat_ebm.py#L245), dòng 245–277; log dòng 17. |

**[Từ repo]** Tên `D2_CatBoost_GLMBoost_3Seed` có trong `pref_families` của `exp_e_ensemble.py` dòng 254, nhưng pool chỉ lấy những tên thực sự tồn tại trong bank candidate. Log và danh sách metadata đóng gói ghi D2 **5 seed**, không có kết quả D2 3 seed riêng. Vì vậy không đếm thêm một biến thể đã chạy chỉ từ tên dự phòng trong code.

<a id="mechanisms"></a>
## 6. Encoder, meta-model, hậu xử lý và bộ chọn

**[Từ repo]** Bảng này hoàn thiện kiểm kê cơ chế học. Một mục có thể đáng một bài học riêng dù không phải base model. “Research” ở đây là script của chính V3, không gộp các nhánh V4/V5.2 trở đi.

| Kỹ thuật / mô hình phụ | Loại và thư viện | Phiên bản thực sự dùng; vai trò | Nguồn |
| --- | --- | --- | --- |
| [Từ repo] TargetEncoder sklearn | Encoder có học nhãn; sklearn | GLM V1, `smooth=50, cv=5`; `fit_transform` cho train, `transform` cho validation/test; sau đó logit và standardize. | V1 cell 13 dòng 64–96. |
| [Từ repo] Bayesian m-estimate log-odds TE | Encoder có học nhãn; NumPy tự viết | Cây V1; GLM và cây V3/V5.1. Tỷ lệ nhóm có smoothing được đổi sang log-odds. Train dùng inner cross-fitting. Đây không phải một mạng Bayesian được fit bằng suy luận hậu nghiệm riêng. | V1 cell 9 dòng 5–32; V3 cell 7 hàm `encode_bayesian_m_estimate`; V51 cell 8 dòng 78–109. |
| [Từ repo] Independent per-key inner permutations | Quy tắc cross-fitting; NumPy | Key int/decimal cây V1; mở rộng có hệ thống trong GLM/cây V3, giữ ở V5.1. Các key khác nhau dùng seed permutation khác nhau; không phải mọi cột TE cùng một partition. | V1 cell 15 dòng 35–39; V3 cell 10 dòng 58–107 và cell 12 dòng 13–25. |
| [Từ repo] SplineTransformer | Biến đổi cơ sở có fit knots; sklearn | V1: spline merchant risk. V3/V5.1: uniform 10 knots cho risk/velocity, quantile 7 knots cho nhóm còn lại, degree 3; rồi scaler. | V1 cell 7 dòng 74–79; V3 cell 10 dòng 145–151; V51 cell 9 dòng 135–141. |
| [Từ repo] One-hot + StandardScaler | Biến đổi/fit tiền xử lý; sklearn | GLM V1/V3/V5.1; OHE và scaler phần lớn fit trong phần train. Ngoại lệ spline V1 xem phần 9. | V1 cell 13 dòng 41–62, 93–120; V3 cell 10 dòng 140–178. |
| [Từ repo] Value/bin frequency, group-relative | Encoder không nhãn; pandas/NumPy | V1 có value frequency; V3/V5.1 thêm frequency bin phân vị và thống kê theo merchant. Đây là input học của GLM/cây, không phải predictor final riêng. | V1 cell 13 dòng 109–120; V3 cell 10 dòng 109–130, cell 12 dòng 27–53. |
| [Từ repo] Seed/fold averaging | Ensemble có trọng số đều; NumPy | V1 XGB ba seed; V3/V5.1 nhiều nhánh 3 hoặc 5 seed. B2/B3 trung bình probability, các nhánh margin trung bình margin. Test V3 còn trung bình folds; full refit V5.1 không phải trung bình các fit outer train cuối. | V1 cell 17 dòng 77–86; V3 cell 10 dòng 199–208, cell 12 dòng 74–86; V51 cell 13. |
| [Từ repo] Nested GLM margin builder | Tạo offset ngoài mẫu; sklearn + code riêng | V3 và V5.1; inner train/validation để mỗi dòng train nhận margin GLM chưa học dòng đó, đồng thời tạo margin apply. Cần fit TE/scaler/spline đúng inner train. | V3 cell 10 dòng 215–249; V51 cell 11 dòng 5–20. |
| [Từ repo] GLM-offset LightGBM / XGBoost / CatBoost | Cơ chế học residual, dùng trong các base model đã liệt kê | B5/B6: `init_score`; C2: `base_margin`; D2: `Pool.baseline`. Không thêm một mô hình meta offset riêng trên 10 cột. | V3 cell 12 dòng 108–125, cell 14 dòng 75–90, cell 16 dòng 75–92; V51 cell 11 dòng 27–90. |
| [Từ repo] Simplex standardized-logit meta | Meta-model ràng buộc; SciPy `minimize(..., method='SLSQP')` | Final V3/V5.1. Chuẩn hóa từng cột từ meta-train, fit weights không âm tổng một, BCE+L2 `1e-4`; optimizer còn fit scale/intercept nhưng hàm chỉ trả weights. SLSQP là thuật toán tối ưu có ràng buộc, không phải một base classifier. | V3 cell 18 dòng 20–79; V51 cell 6 dòng 33–58, 187–192. |
| [Từ repo] Equal rank / equal standardized logit | Ensemble đối chứng, không học weights; SciPy/NumPy | Có so trong V3 notebook cuối và scripts; không thắng simplex trong artifact final. | V3 cell 18 dòng 59–89; `exp_e_ensemble.py` dòng 144–152. |
| [Từ repo] Gaussian rank / equal Gaussian rank | Hậu xử lý rank sang phân vị phân phối chuẩn; SciPy `stats.norm.ppf` | Có ở script nghiên cứu V3; không là đường ensemble final và không có trong ba phương pháp chạy của notebook phát hành. | `exp_e_ensemble.py` dòng 62–65, 153–156, 267–278. |
| [Từ repo] Greedy hill climbing | Bộ học trọng số ensemble theo ROC-AUC; NumPy/sklearn | Research V3 thử trên rank, standardized logit, Gaussian rank. Lần lượt thêm thành viên vào blend nếu AUC tăng; không dùng trong final V3/V5.1. | `exp_e_ensemble.py` dòng 73–89, 157–169. |
| [Từ repo] Logistic stacking `lr_stdlogit` | Meta-model tuyến tính; sklearn LogisticRegression | Research V3: `C=0.01,0.05,0.20` trong vòng so full pool; không phải meta được chọn final. Input là các cột score nền đã standardize, khác GLM nền nhận đặc trưng giao dịch. | `exp_e_ensemble.py` dòng 175–184, 267–278; sau pruning chỉ so C 0.05/0.20 ở dòng 313–323. |
| [Từ repo] Platt calibration | Logistic một cột; sklearn LogisticRegression | Final V3/V5.1; `C=10,max_iter=1000`, slope phải dương. Input là một score ensemble; không nhận raw 24 feature hoặc 10 cột trực tiếp. | V3 cell 20 dòng 5–20; V51 cell 6 dòng 194–197. |
| [Từ repo] Hygiene gate candidate | Bộ lọc score; NumPy/sklearn | Research V3 giữ candidate nếu `drift<0.005` và `0.90<=spread<=1.10`; drift/spread lấy từ OOF/test score, không phải test AUC. | `exp_e_ensemble.py` dòng 45–69. |
| [Từ repo] Leave-one-out pruning | Bộ chọn thành viên theo ensemble AUC | Script V3 bỏ từng **mô hình/cột**, không phải leave-one-row-out CV. Chấp nhận bỏ nếu delta ≥−3e-6; final loại C1/D3. Notebook phát hành có 10 tên cố định rồi kiểm lại việc bỏ từng tên. | `exp_e_ensemble.py` dòng 287–308; V3 cell 18 dòng 99–105; FINAL_RESEARCH_REPORT §5.2. |
| [Từ repo] Chọn phương pháp bằng OOF argmax | Bộ chọn rule | Script V3 so nhiều rule; notebook phát hành chạy ba rule rồi `max` AUC. V5.1 dùng thẳng simplex trong `blend()`, không lặp cuộc thi giữa nhiều rule. | `exp_e_ensemble.py` dòng 267–285, 313–331; V3 cell 18 dòng 84–93; V51 cell 6 dòng 187–192. |
| [Từ repo] Early stopping và pilot rounds | Bộ chọn số vòng; LightGBM/XGBoost/CatBoost | V3 có cấu hình cố định hoặc inner validation tùy nhánh. V5.1 dùng năm pilot rồi chốt median×1.10 cho C0/B6/C2/D1/D2; các fit cuối dùng rounds đã chốt. | V3 cell 12/14/16; V51 cell 12 dòng 40–67, cell 13 dòng 4–17. |
| [Từ repo] Paired stratified bootstrap | Phép chẩn đoán bất định; NumPy/sklearn | V1 vừa chẩn đoán vừa gate selector; V3 chẩn đoán ensemble với predictor đối chứng. Không sinh mô hình nền hoặc nhãn mới. | V1 cell 21 dòng 25–48, cell 23; V3 cell 18 dòng 119–159. |

**[Kiến thức nền]** Một phép biến đổi tăng đơn điệu giữ thứ tự của score. Vì vậy calibration với slope dương không tự nâng AUC của một score cố định; nó có thể đổi cách score ấy ảnh hưởng khi phối với các score khác. Một weight lớn cũng không tự bằng đóng góp AUC lớn: các cột có thể tương quan và một mô hình có thể còn cấp offset cho mô hình khác.

<a id="lineage"></a>
## 7. Điều gì được kế thừa, điều gì được thay thế?

**[Từ repo]** Sơ đồ dưới biểu diễn quan hệ giữa các phiên bản, không ngụ ý phải train V1 trước khi chạy predictor V3. Nguồn: Canonical_Flow §2–7; V3 cell 18 dòng 144–159 chỉ dùng OOF V1 cho chẩn đoán; V51 cell 6 `base_frozen`, cell 13 `full_refit` đọc bank V3.

```mermaid
flowchart LR
    V1["V1: GLM + LGB + XGB\nrank blend cố định + gate"]
    E["Nghiên cứu legacy\nfeature / TE / spline / seed"]
    V3["V3 research = release V2\n10 cột, 4 họ\nsimplex + Platt"]
    BANK["OOF / test / margins V3\n20 NPY + 1 NPZ + manifest"]
    V51["V5.1 full refit\n10 cột cùng recipe\nmeta từ OOF V3"]
    V1 -. "phương pháp và đối chứng" .-> V3
    E -. "ý tưởng đã chọn" .-> V3
    V3 --> BANK
    BANK --> V51
```

| Khía cạnh | V1 | V3 | V5.1 |
| --- | --- | --- | --- |
| [Từ repo] Mô hình nền | Một GLM, một LGB, XGB ba seed. | Hai GLM, bốn cột LGB, hai XGB, hai CatBoost. | Giữ 10 cột V3; B5 vẫn là tập con B6. |
| [Từ repo] GLM | TargetEncoder sklearn; spline một biến đã fit trước CV. | TE tự viết, spline uniform/quantile fit trong hàm GLM, seed bagging; A4 mở rộng TE. | Giữ recipe, fit toàn train cho test; vẫn cross-fit train encoding/margin. |
| [Từ repo] Cây | LGB/XGB depth 2, không dùng offset GLM. | Cây độc lập + cây dùng GLM offset; CatBoost xuất hiện. | Cùng họ/cấu hình chính; đổi scope fit và chính sách rounds cuối. |
| [Từ repo] Trộn | Rank 45/35/20 hoặc fallback 50/50. | Simplex standardized logits; chọn rule trên OOF; Platt một cột. | Fit simplex/Platt từ OOF V3; áp lên test full refit. |
| [Từ repo] OOF và test | CV 5-fold seed42; output test là rank score. | Bank 5-fold seed42; output test đã Platt. | Không có OOF riêng xác nhận policy full refit; output test có probability. |

**[Từ repo]** Nguồn cho bảng kế thừa: V1 cells 7, 11, 13, 15, 17, 21–25; V3 cells 5, 10–20; V51 cells 6, 9, 11–13. Chuyển từ V3 sang V5.1 giữ `bank[m][0]` là OOF cũ rồi thay **chỉ phần test** trong `changed`; không lấy prediction in-sample của các full models để tự tạo OOF. Nguồn trực tiếp: V51 cell 13 dòng 23–24.

**[Từ repo]** OOF được ghi của V1 là `0.9508988577291527`; của V3 là `0.9510770826396684`. Những con số này là kết quả lịch sử trong summary/Canonical_Flow, không được tính lại ở lượt kiểm kê. Không gán AUC V3 cho V5.1 hoặc blend B. Nguồn: `V3_final_ensemble_summary_original.json`, trường `v1_ens_oof_auc`/`final_oof_auc`; Canonical_Flow §9.

<a id="legacy"></a>
## 8. Các mốc legacy trên đường nghiên cứu: mức biết đến đâu ghi đến đó

**[Từ repo]** `REFERENCE_AUDIT` gốc nói đã xem E0–E7, nhưng gói research V3 hiện có không chứa thư mục `archive/legacy_experiments/`. Vì vậy bảng này ghi sự tồn tại/ý tưởng theo audit, không đặt cell giả hoặc ngụ ý đã đọc source legacy gốc. Nguồn: danh mục ZIP trong [source_manifest](evidence/source_manifest.json); `V3_REFERENCE_AUDIT_original.md` §2; Canonical_Flow §4.

| Mốc | Kỹ thuật/mô hình được tài liệu ghi | Quan hệ với V3 | Source notebook/cell gốc |
| --- | --- | --- | --- |
| [Từ repo] E0–E2; các nhánh không được audit mô tả riêng | ⚠️ KHÔNG TÌM THẤY mô tả đủ để lập cấu hình mô hình cụ thể. | Không tự dựng thêm một predictor bắt buộc trong lineage. | ⚠️ KHÔNG TÌM THẤY. |
| [Từ repo] E3.2 | Merchant-relative `mrs_rel_mc`, `amt_rel_mc`. | Feature hiện diện trong builder V3. | Source E3.2: ⚠️ KHÔNG TÌM THẤY; code kế thừa: V3 cell 12 dòng 27–41. |
| [Từ repo] E4.3 | Frequency khoảng 20 bin phân vị. | Builder V3 có frequency cho ba biến. | Source E4.3: ⚠️ KHÔNG TÌM THẤY; V3 cell 12 dòng 43–50. |
| [Từ repo] E5.1e | LightGBM trên V1_base60 + merchant-relative + bin frequency. | B0 là đối chứng tái dựng hướng này; sau đó chọn recipe cây 69 cột. | Source E5.1e: ⚠️ KHÔNG TÌM THẤY; `exp_b_lgb.py` dòng 165–175 và `v3_tree_features.py`. |
| [Từ repo] E6 | LightGBM thêm interaction/qbin/hierarchical/point-spike TE. | Audit ghi cả bốn biến thể giảm single-model AUC; không tự nhập chúng vào final. | ⚠️ KHÔNG TÌM THẤY source/cell; chỉ audit §2. |
| [Từ repo] E7_GLM | Spline, CVV×auth OHE, tương tác cờ, vectorized TE. | Nền ý tưởng cho GLM V3; không phải prediction V1 bắt buộc nạp vào final V3. | ⚠️ KHÔNG TÌM THẤY source E7; các block hiện tại ở V3 cell 10. |
| [Từ repo] E7_LGB_3S | LightGBM ba seed `(7,42,2026)`. | Nền ý tưởng seed averaging và feature cây. | ⚠️ KHÔNG TÌM THẤY source E7; audit §2. |

<a id="gaps"></a>
## 9. Mâu thuẫn, giới hạn và các tên dễ kéo sai phạm vi

| Vấn đề | Điều code/artifact cho thấy | Cách ghi trong giáo trình |
| --- | --- | --- |
| [Từ repo] V2 và V3 | Research V3 CSV trùng byte với release V2; notebook V3 cũng khớp nguyên byte notebook release V2. | Gọi “V3 research, tên phát hành V2”; không tạo một mô hình V2 riêng ở giữa. Nguồn: audit của lượt này và Canonical_Flow §1/5. |
| [Từ repo] A3 khác tên recipe A1 | Lệnh đăng ký A3 truyền variant A1, C=1.0, 5 seed; A1 thí nghiệm trước dùng C=0.5, một seed. | Tách ID thành viên khỏi tên recipe; không ghi A3 là thuật toán mới khác logistic. Nguồn: V3 cell 10 dòng 254; exp_a_glm.py dòng 373, 393. |
| [Từ repo] B5 không độc lập B6 | B5 trung bình ba trong năm prediction seed B6. | Dạy phép lấy trung bình có giao tập và phụ thuộc giữa thành viên. Nguồn: V3 cell 12 dòng 131–137; V51 cell 13 dòng 21. |
| [Từ repo] “EBM” ở tên script | Script `exp_d_cat_ebm.py` fit D3 bằng HistGradientBoostingClassifier. | D3 là HistGBDT đã thử và bị loại; không giải thích thuật toán EBM như thành phần final V3. Nguồn: script dòng 245–277. |
| [Từ repo] “Natural cubic spline” ở V1 | Code gọi `SplineTransformer(n_knots=7, degree=3, extrapolation='linear', include_bias=False)` và fit train+test trước CV; không khai báo một điều kiện biên natural riêng. | Trình bày đúng lời gọi; không dùng comment để khẳng định loại spline hoặc scope fit. Nguồn: V1 cell 7 dòng 74–80. V3 đổi scope sang fit_rows ở cell 10 dòng 145–151. |
| [Từ repo] “Strict nested” ở tên/meta report | Meta split dùng bank OOF nền đã có; lựa chọn hyperparameter, thành viên và rule cũng dùng các OOF này. Base models không được dựng lại hoàn toàn bên trong mỗi meta-training split. | Không gọi đây là validation outer-nested độc lập của toàn quy trình lựa chọn/huấn luyện. Nguồn: V3 cell 18 dòng 46–112; exp_e_ensemble.py dòng 120–192, 267–331; exp_a_glm.py dòng 379–390. |
| [Từ repo] Calibration và metric OOF | Platt fit trên toàn score OOF và y, rồi code tính log loss/Brier trên chính các dòng đó. Slope dương được assert. | AUC score cố định được giữ; log loss calibration ở đây không là đánh giá calibration held-out độc lập. Nguồn: V3 cell 20 dòng 5–20. |
| [Từ repo] “Convex” trong docstring simplex | Code có tham số chung `a*(Zs@w)+b`, ràng buộc weights, bounds cho a,b; trả lại w. | Ghi đúng optimizer và mục tiêu; không khẳng định toàn tham số hóa chung là strictly convex chỉ từ tên hàm. Nguồn: V3 cell 18 dòng 20–43. |
| [Từ repo] V5.1 có EBM/ExtraTrees/ranking/external trong code dùng chung | `TASK='refit'` đặt `variants=[]`, gọi `full_refit(); return` trước `all_variants`. | Những tên này không phải mô hình đã tham gia tạo CSV V5.1 đang xét. Nguồn: V51 cell 4 dòng 1; cell 15; cell 16 dòng 20–40. |
| [Từ repo] OOF V5.1 | V5.1.zip chứa test/full-refit caches, không có OOF riêng của policy refit; code giữ OOF V3. | ⚠️ KHÔNG TÌM THẤY validation riêng xác nhận full refit cải thiện ROC-AUC. Nguồn: ZIP members và V51 cell 13 dòng 23–24. |
| [Từ repo] Chiều cột GLM | Metadata lịch sử ghi A3=209, A4=248. Số cột có thể phụ thuộc category có mặt trong scope fit; lượt này không fit design matrix. | Gắn nhãn “số cột theo metadata lịch sử”; không hứa mọi fold/môi trường mới đều có đúng shape này. Nguồn: `research_v3/checkpoints/A3_GLM_Bag5_meta.json`, `A4_GLM_Lead2Slim_Bag5_meta.json`, trường `meta.n_cols`. |
| [Từ repo] AUC trong manifest cho file test | Trường `auc` của file test lặp metadata OOF của thành viên. | Không gọi đó là test ROC-AUC; test không có nhãn fraud trong các CSV này. Nguồn: v3_manifest.json, cặp `*_oof.npy`/`*_test.npy`. |
| [Từ repo] Tên “V3” trong GLM/ hoặc Final_Results | GLM notebook audit chứa source GM L2/RealMLP; README Final95237 gọi checkpoint GM L2 và các nhánh atomic/velocity. Đây là họ nghiên cứu khác. | Không đưa RealMLP, TabM, atomic smoother… vào luồng Frozen V1 → research V3 → V5.1 vì trùng tên v3. Nguồn: GLM/S6E11_GM_V2_Audit.ipynb cell 4, biến `frozen_v2_source`; GLM/Phan_tich_chi_tiet_EDA_S6E11_20261129.md §1–2; S6E11_Final_Results_95.237.zip!research_s6e11_chatgpt_breakthrough/README.md. |
| [Từ repo] Grandmaster A và blend B | A là pin CSV GM gốc. B là logit blend A/V5.1 80/20; chúng không phải các tầng bắt buộc trong V5.1. | Giữ A/B làm hai mốc riêng; không đưa OOF V7.3 vào bảng OOF B. Nguồn: AGENTS.md; Canonical_Flow §5/9. |

**[Suy luận]** Ba cơ chế dễ bị hỏi khó nhất khi thuyết trình là: (1) vì sao OOF ở base layer chưa chứng minh meta/selection được kiểm định độc lập toàn pipeline; (2) vì sao LightGBM cần cộng lại offset nhưng XGBoost/CatBoost đã chứa offset trong margin output; (3) vì sao dùng meta học từ OOF CV cho score full refit là một giả định chuyển thang cần đánh giá, chứ không tạo OOF full refit. Các nguồn code ở bảng trên đủ để dạy đúng ba điểm này; chưa có ablation mới để định lượng tác động từng điểm.

**[Từ repo]** Không có thành viên final nào còn chưa xác định được thuật toán hoặc vai trò từ code. Phần chưa biết là cấu hình/source đầy đủ của các legacy không đóng gói, và bằng chứng đánh giá riêng policy V5.1. Những khoảng trống này đã được ghi `⚠️ KHÔNG TÌM THẤY`; không yêu cầu người học tự đoán một thuật toán vốn đã thấy rõ trong source.

<a id="verification"></a>
## 10. Kiểm chứng thực sự đã chạy và điểm bàn giao

**[Từ repo]** [99_verification_log.md](99_verification_log.md) đối chiếu 45 khẳng định trực tiếp với source; audit process mới EXIT0 có 147 phép kiểm PASS. Thời gian ghi trong log của lần chạy hiện tại. Các phép kiểm gồm code, 21 file frozen bank đúng SHA, shape/thang/finite, member order, seed cache, công thức rounds và CSV. PASS không có nghĩa mô hình training FULL đã chạy hoặc mọi tuyên bố validation trong report gốc đã được chứng minh.

**[Từ repo]** Đã chạy notebook00 trên bản sao nguyên byte qua `run_smoke.py` nguyên byte trong workspace tạm nằm dưới `reports/deep_dive_models/`. Runner báo SMOKE, CPU, 512 ID test thật; không train. Ba CSV đã đọc lại: đầy đủ/duy nhất/đúng tập và thứ tự ID, schema `id,is_fraud`, finite và [0,1]. Max sai số công thức B sau đọc lại là `5.551115123125783e-17`. [stdout](evidence/smoke/smoke_stdout.txt) và [CSV blend](evidence/smoke/smoke_submission.csv).

**[Từ repo]** Chưa chạy bất kỳ base-model training, optimizer simplex hoặc calibration mới nào. Python audit có sẵn NumPy/pandas; không có SciPy/sklearn/LightGBM/XGBoost/CatBoost trong interpreter đó, và không cài thêm. Điều này không cản đọc source/artifact hoặc smoke notebook00; không ghi PASS cho thuật toán FULL chưa chạy. Không dùng Kaggle CLI/API/trình duyệt, không submit.

**[Từ repo]** Dừng tại bảng kiểm kê theo mốc được yêu cầu trong phần “Quy trình”, bước 1 của prompt. Bộ giáo trình nhiều bài, bài tập, DOCX và ZIP toàn bộ thuộc các bước tiếp theo; không đánh dấu chúng hoàn thành trong lượt bàn giao này. Tất cả file mới của bước kiểm kê nằm trong thư mục này; [README.md](README.md) liệt kê đường dẫn tuyệt đối và cách tái lập.
