# Kiến thức nền và giải phẫu champion

[Về tổng quan](PROJECT_OVERVIEW.md) · [Dòng thời gian](03_timeline.md) · [Cách chạy](04_howto_run.md) · [Từ điển](06_glossary.md)

Mục lục: [4. Kiến thức nền](#s4) · [6.1 Pipeline tổng thể](#pipeline) · [6.2 Truy nguồn](#lineage) · [6.3 C68](#c68) · [6.4 Feature M](#features) · [6.5 Mô hình M](#pillars) · [6.6 OOF và refit](#oof) · [6.7 Meta và trọng số](#meta) · [6.8 Chọn CSV](#export) · [6.9 Đọc từng cell](#cells).

<a id="s4"></a>
## 4. Kiến thức nền cần có

### 4.1 Một dòng dữ liệu đi qua mô hình như thế nào?

**Feature/predictor** là thông tin đầu vào, ví dụ số tiền và loại merchant. **Target/label**, nhãn cần dự đoán, là `is_fraud` trong train. **Fit/train** là học quy luật từ dữ liệu có nhãn; **predict/inference** là áp quy luật đã học cho dòng mới. **Hyperparameter**, siêu tham số, là lựa chọn do người viết đặt, như độ sâu cây; khác với trọng số mô hình được học khi fit. Trong NB37, ID là khóa ghép chứ không phải feature. (Nguồn: NB37 cell 6 → ORIGINAL_CELLS[4,9,11,13,15].)

**Feature engineering (FE)** là tạo cách biểu diễn có ích từ cột gốc. Ví dụ minh họa: từ số tiền 12,34 lấy phần lẻ 34, hoặc xem số tiền cao/thấp thế nào so với các giao dịch cùng merchant. Việc tính thêm cột không tự tạo thông tin mới, nhưng có thể giúp một mô hình học quan hệ dễ hơn. FE xuất hiện trong nhiều notebook; NB37 sử dụng digit keys, target encoding, count và AUX.

### 4.2 CV, OOF và các lớp chia fold

Nếu đánh giá trên chính dữ liệu mô hình đã học, điểm có thể quá đẹp. **Cross-validation (CV)** giải quyết bằng cách chia train thành các **fold**, lần lượt giữ một fold ngoài training. **StratifiedKFold** cố giữ tỷ lệ gian lận tương tự giữa các fold. Khi ghép prediction giữ ngoài của mọi fold về đúng dòng, ta có **OOF**.

Ví dụ minh họa với ba fold A/B/C: mô hình học B+C dự đoán A, học A+C dự đoán B, học A+B dự đoán C. Mỗi dòng có prediction do mô hình chưa học nhãn dòng đó tạo ra. Phải giữ cả ID và fold để biết prediction thuộc dòng nào. Trong NB37, chia chính là **10 fold, shuffle=True, seed 2026**. Seed là số khởi tạo bộ sinh ngẫu nhiên để các lần chia/học có thể lặp lại theo cùng cấu hình. (Nguồn: NB37 cell 6 → ORIGINAL_CELLS[3,4].)

**Outer fold** là vòng ngoài dùng đánh giá; **inner fold** là chia tiếp trong phần được phép học để tạo feature, offset hoặc chọn cấu hình. Cần hỏi “inner của tầng nào?”: inner TE, inner GLM offset, early-stopping holdout và meta-fold không phải cùng một vòng. **Nested validation** đúng nghĩa cho toàn hệ cần giữ nhãn outer-held ngoài mọi bước huấn luyện và chọn bên trong. Hãy đọc giới hạn cụ thể ở [mục 9](PROJECT_OVERVIEW.md#s9), thay vì coi chữ `nested` trong tên hàm là chứng nhận.

### 4.3 Ensemble, blending và stacking

**Ensemble** là tên chung cho kết hợp mô hình. Ví dụ minh họa: nhiều chuyên gia đánh giá một giao dịch, rồi một quy tắc hợp nhất ý kiến của họ.

- **Blending** trong tài liệu này là phối prediction theo tỷ lệ đã định, ví dụ C68/M 50/50. Từ blending đôi khi được dùng khác trong tài liệu ML; ở repo này cần đọc đúng công thức.
- **Stacking** dùng một mô hình khác học cách kết hợp prediction của các mô hình nền. Mô hình phối gọi là **meta-model/stacker**; mô hình nền gọi là **base model/pillar**, tức nhánh dự đoán.
- Học stacker trên prediction in-sample, tức prediction của dòng đã được mô hình học, có thể gây **leakage**: thông tin không được phép biết lúc đánh giá lọt vào quá trình học. OOF giúp giảm vấn đề này ở tầng base, nhưng cần kiểm cả quan hệ giữa các tầng.

Trong NB37, bên trong M có stacking; ngoài cùng giữa C68 và M là blending với hai tỷ lệ cố định. Không có bước tối ưu tỷ lệ ngoài cùng bằng OOF trong notebook này. (Nguồn: NB37 ORIGINAL_CELLS[17,19]; cell 8 `BLEND_WEIGHTS`.)

### 4.4 Xác suất, odds, logit và sigmoid

Với xác suất p, **odds** là `p/(1-p)`, tỷ số giữa khả năng xảy ra và không xảy ra. **Logit** là `ln(p/(1-p))`, đưa xác suất vào thang số thực. **Sigmoid** là `1/(1+exp(-z))`, đổi ngược logit thành xác suất.

Ví dụ minh họa: p = 0,5 có odds 1 và logit 0. Phối xác suất trực tiếp và phối logit cho kết quả khác nhau. Phối logit 50/50 tương đương lấy trung bình nhân odds. Đó là công thức NB37 dùng; trước logit ngoài cùng, p được clip vào `[1e-12,1-1e-12]` để tránh log của 0. (Nguồn: NB37 cell 8, `logit_blend`.)

Hàm logit tăng đơn điệu nên tự đổi một vector p thành logit không đổi thứ tự của vector đó. Nhưng **phối nhiều vector trên các thang khác nhau có thể đổi thứ tự**, do đó AUC blend phải tính từ prediction sau phối; không lấy trung bình các AUC đầu vào.

### 4.5 Các họ mô hình

| Khái niệm | Giải thích đơn giản | Vì sao dự án dùng, xuất hiện ở đâu |
|---|---|---|
| GLM/logistic regression | Cộng các feature có trọng số thành logit rồi dùng sigmoid. GLM là mô hình tuyến tính tổng quát | Feature spline/digit/TE làm mô hình tuyến tính biểu diễn được quan hệ phức tạp; Grandmaster, V5.1, C68, F01e trong NB37 |
| GBDT | Nhiều cây nhỏ học nối tiếp để sửa lỗi của các cây trước | Học ngưỡng/tương tác trên bảng; LightGBM, XGBoost, CatBoost xuất hiện từ references đến NB37 |
| LightGBM | Một thư viện gradient boosting cây; có cấu hình phát triển cây theo lá | Dùng làm mô hình độc lập/phần dư và AUX; NB01, 08, 11–14, C68, AUX M |
| XGBoost | Gradient boosting hỗ trợ `base_margin`, điểm nền trước cây | Cây sửa logit GLM/stack; NB06, 11–14, F02e/F03a của M |
| CatBoost | Boosting với hỗ trợ biến phân loại và thống kê có thứ tự | Nghiên cứu nhánh category và residual; NB03, 14, C68; NB37 không train CatBoost mới trong M |
| EBM | Explainable Boosting Machine: cộng các hàm theo từng biến và một số tương tác đôi | Bổ sung kiểu chia nhỏ trục khác; Grandmaster và F03b của M |
| MLP/DL tabular | Mạng neural nhiều lớp học quan hệ phi tuyến từ dữ liệu bảng | ResMLP ở NB04, DCNv2 ở NB07, RealMLP trong M; DL là deep learning |
| RealMLP | Thư viện mạng cho bảng với preprocessing, embedding và ensemble tích hợp | F04c của M; không phải mô hình ngôn ngữ hay mô hình pretrained văn bản |
| TabM | Mạng nhiều head chia sẻ phần tính toán, tạo nhiều dự đoán neural | Một nhánh residual của C68; không phải RealMLP của M |
| Kernel/Nystroem | Biểu diễn độ giống với các điểm đại diện để mô hình tuyến tính học quan hệ phi tuyến | Hướng NB09, không phải một pillar trong CORE4 cuối của NB37 |

Nguồn hiện diện mô hình: [references/Grandmaster](../../references/S6E11_Grandmaster.ipynb), cell 0, 1, 9; [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), cell 6; [C68](../../outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb), cell 12; notebook 01/03/04/07/08/09 cell 0 và cell mô hình. Bảng là giải thích khái niệm; không khẳng định họ nào luôn mạnh hơn.

### 4.6 Các feature và kỹ thuật thường gặp

**One-hot encoding (OHE)** là tạo cột cờ cho từng loại, để mã loại không bị hiểu nhầm là độ lớn. **Spline** là tập hàm cong ghép từ nhiều đoạn; **hinge** là hàm có điểm gãy, như `max(0,x-k)`. Nhờ chúng, GLM vẫn tuyến tính theo trọng số nhưng quan hệ với giá trị gốc có thể cong. NB37 F01e dùng spline và hinge. (Nguồn: ORIGINAL_CELLS[6].)

**Target encoding (TE)** thay một nhóm/giá trị bằng thống kê nhãn của nhóm đó. Ví dụ minh họa: thay loại merchant bằng tỷ lệ gian lận đã ước lượng từ phần train hợp lệ. Nhóm hiếm cần **smoothing/shrinkage**, tức co tỷ lệ về mức chung để tránh tin quá mức vào vài dòng. **Empirical Bayes (EB)** ở đây dùng dữ liệu để xây prior, mức tham chiếu chung, rồi cập nhật bằng số đếm của nhóm. **Backoff** là lùi về mức tổng quát hơn khi khóa quá hiếm hoặc chưa từng gặp. Training TE phải cross-fit, tức mỗi block nhận map từ các block khác. (Nguồn áp dụng: NB37 ORIGINAL_CELLS[6], C68 cell 6, 12.)

**Frequency/count encoding** đo mức phổ biến của một khóa, không cần nhãn gian lận. **Leave-one-out count** trừ chính dòng đang đo để không tự đếm mình. **Density** trong các notebook này là độ dày số quan sát quanh giá trị/nhóm, không nhất thiết là hàm mật độ xác suất chuẩn hóa đầy đủ. **Peakiness** là độ nổi của số đếm ngay tại một giá trị so với vùng lân cận. Ví dụ minh họa: giá trị 10,00 xuất hiện dày hơn các giá trị sát nó. NB12 thử robust/class-conditional density; NB13 thử peakiness; C68 có atomic-window statistics; M dùng KCNT. Chúng khác định nghĩa và không được tráo tên. (Nguồn: NB12 cell 6; NB13 cell 6; NB37 ORIGINAL_CELLS[6].)

**Group z-score** so một giá trị với trung bình và độ lệch chuẩn trong cùng nhóm. **AUX/auxiliary target** là mục tiêu phụ: dự đoán một cột quan sát được từ các cột khác rồi dùng prediction/phần sai lệch làm feature. M dùng AUX cho velocity và số tiền; đây không phải nhãn do LLM tạo. (Nguồn: NB37 ORIGINAL_CELLS[6,7].)

**Offset/base margin** là logit nền được đưa vào mô hình phần dư. Có thể hiểu mô hình thứ hai chỉ phải học “cộng/trừ thêm bao nhiêu” lên ý kiến ban đầu. **Residual** nghĩa là phần cần hiệu chỉnh; với cây phân loại dùng offset, không nên đơn giản hóa thành luôn fit trực tiếp `y-p`. (Nguồn: NB37 ORIGINAL_CELLS[9].)

**Focal loss** là ý tưởng giảm sự chi phối của ví dụ dễ, chú ý hơn vào ví dụ khó. Repo có một biến thể `Convex Beta-Focal Log-Odds`, với công thức gradient/Hessian riêng và khôi phục thang Bayes; không gọi mọi focal trong repo là focal tiêu chuẩn. Nó ở NB08/NB14, **không phải objective của hai XGBoost cuối trong M**, vốn dùng `binary:logistic`. (Nguồn: NB08 cell 6; NB14 cell 4; NB37 ORIGINAL_CELLS[9,11].)

**Regularization** phạt độ phức tạp để hạn chế học quá mức. Với LogisticRegression, C nhỏ hơn thường thể hiện regularization mạnh hơn trong cùng cách biểu diễn. **Early stopping** chọn số vòng khi metric trên tập kiểm bên trong không cải thiện; **full refit** học lại trên toàn bộ train sau khi recipe đã khóa. **Bagging/multi-seed** phối nhiều lần fit để giảm nhạy với chia mẫu/khởi tạo; không bảo đảm giảm phương sai theo một tỷ lệ chính xác chỉ từ số seed. (Nguồn áp dụng: NB12; NB37 ORIGINAL_CELLS[9,11,19].)

<a id="s6"></a>
## 6. Giải phẫu champion: notebook 37

<a id="pipeline"></a>
### 6.1 Toàn pipeline từ dữ liệu đến CSV

```mermaid
flowchart TD
    D["train / test / sample_submission"] --> K["Raw + digit keys + crossfit TE/count + AUX"]
    K --> G["F01e Frontier GLM: tạo offset"]
    G --> X["F02e residual XGBoost"]
    K --> S["F03a standalone XGBoost"]
    D --> R["F04c RealMLP: feature riêng"]
    D --> E["F03b EBM: raw + digit, không fraud TE"]
    X --> CORE["CORE4 base predictions"]
    S --> CORE
    R --> CORE
    E --> CORE
    CORE --> RD["Residual decomposition meta"]
    CORE --> RL["Rank-logit logistic meta"]
    RD --> MM["M: hai meta phối logit 50/50"]
    RL --> MM
    MM --> M["M_rebuilt: phối logit CV10 / full-refit 50/50"]
    C["C68 CSV đã có: ensemble tám pillar"] --> B["Phối ngoài trên logit C68 / M"]
    M --> B
    B --> F["submission_c68_50_m50.csv"]
    C --> O["submission.csv: giữ nguyên C68"]
```

Sơ đồ tóm tắt mã NB37, cell 6 → ORIGINAL_CELLS[4–19], cell 8. Mỗi recipe CV và refit đi qua hai meta rồi mới phối; không hiểu mũi tên cuối như gộp feature train/test trước khi học.

**C68 không được train lại trong NB37.** Notebook nhận đúng CSV C68 có sẵn và chỉ tái huấn luyện M. Các tham số của C68 dưới đây giải thích thành phần đầu vào; chúng không phải các lệnh training mới của NB37.

<a id="lineage"></a>
### 6.2 Truy nguồn mọi đầu vào cần thiết

| Đầu vào/thành phần | Nguồn tạo hoặc lưu | NB37 dùng ở đâu | Độ đầy đủ của lineage |
|---|---|---|---|
| Train/test/sample chính thức | `data/`; ở Kaggle gắn dataset cuộc thi | Cell 8 phát hiện đường dẫn và hash; nguồn M cell 4 đọc CSV | Hash local khớp context lần FULL đã nhận |
| C68 CSV | `outputs/champion94868_drive_audit_20261207/received/root/Pure ML and Deep Learning Fraud Detection Pipeline.csv` | Cell 8, `FULL_C68_SHA`, `aligned_probs`, `export_blends` | Hash khớp root CSV, artifact CSV, saved output và ledger EXP041 theo báo cáo 38 |
| Code tạo C68 | `outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb` | Không được thực thi bởi NB37; nguồn giải thích endpoint | Có notebook/summary/ledger; thiếu final C68 OOF cùng calibration params để dựng matched blend OOF |
| Code M lịch sử | Notebook gốc có SHA `9de47ca59e7ccbb4bd67f07f2bb0573f7ec12fb6c09ebc954e1c87c142332c76` | Toàn bộ 14 code cell nằm trong `ORIGINAL_CELLS` ở cell 6 | Không cần file Downloads khi chạy Kaggle; source text trong `outputs/mldl_champion_comparison_20261207/mldl_source.txt` |
| M rebuilt OOF và test | Chính NB37, nguồn nhúng cell 9/11/13/15/17/19 | Cell 8 đọc M, xuất OOF có ID/fold và phối CSV | Có artifact lần FULL: `received_20261208/` và `results_nb37.zip` |
| Resume input | Output NB37 trước đó có `nb37_checkpoint.json` và numeric cache | Cell 8, `RunState.restore` | Tùy chọn; không nhận cache tự do không cùng manifest/context |
| Fixture local | `smoke_inputs/c68_blend_probe.csv`, `mldl_synthetic_probe.csv`, sample | Nhánh SMOKE cell 8 | C68 là lát thật; M là mô phỏng, không phải kết quả mô hình |

Nguồn: NB37 cell 0, 6, 8; [reports/37_MLDL_Rebuild_Blend_Kaggle_Handoff_20261207.txt](../37_MLDL_Rebuild_Blend_Kaggle_Handoff_20261207.txt); [reports/38…](../38_Champion94868_MLDL62_Blend_Assessment_20261207.txt); [reports/40…](../40_NB37_FULL_Results_20261208.txt).

Vì thế, **không có cạnh phụ thuộc bắt buộc NB24 → NB37**, cũng không phải phải chạy 00–36 để chạy 37. NB37 dùng source được nhúng và một endpoint C68 từ nhánh nghiên cứu khác. Các dự đoán A/V5.1 và ZIP 95.237 là mốc lịch sử, không được nạp vào công thức champion NB37. (Nguồn: toàn bộ luồng đọc input NB37 cell 8.)

<a id="c68"></a>
### 6.3 Bên trong C68, endpoint được giữ nguyên

C68 dùng các nhóm feature giá trị gốc, chữ số, spline, tương tác, EB phân cấp, độ lệch theo nhóm, “behavioral surprise” từ Ridge và atomic windows. Behavioral surprise là độ lệch so với giá trị mô hình phụ cho là bình thường theo ngữ cảnh; Ridge là hồi quy có phạt bình phương hệ số. (Nguồn: [source C68 dạng text](../../outputs/champion94868_drive_audit_20261207/improved_source.txt), phần feature và `train_bundle`; notebook C68 cell 6, 8, 12.)

| Pillar C68 | Cấu hình chính có trong source | Vai trò |
|---|---|---|
| `enh_dense_glm` | Logistic GLM C=0,0035; solver Newton–Cholesky FP64 | Nền enhanced GLM |
| `glm_8block_c004` | C=0,0040; TE 8 block | Một GLM bổ sung, không thay hết encoder nền |
| `enh_prunedte_res_cb` | CatBoost depth 4/5; learning rate 0,028 | Cây sửa logit GLM |
| `enh_prunedte_res_lgb` | LightGBM 4/6 lá; learning rate 0,024; L2 22 | Cây residual nông |
| `cal_zerote_res_xgb` | Lossguide XGBoost 6 lá; learning rate 0,025 | Feature không fraud TE; training offset GLM có calibration |
| `stand_lgb_ms` | LightGBM 4/6 lá; learning rate 0,03; L2 5 | Học độc lập với nhiều mức smoothing TE |
| `stand_cb_ms` | CatBoost depth 5/6; learning rate 0,035 | Nhánh cây độc lập bổ sung |
| `enh_res_tabm16` | TabM residual 16 head; periodic embedding; dropout 0,15; trung bình trọng số cuối | Mạng neural sửa logit nền |

Nguồn toàn bảng: notebook C68 cell 10, 12; source text khoảng phần `ZeroInitResTabM16`, `ACTIVE_PILLARS`, `train_bundle`; đối chiếu [reports/38…](../38_Champion94868_MLDL62_Blend_Assessment_20261207.txt). Các dấu `/` biểu thị hai cấu hình được source chọn, không phải khoảng quét tham số.

CV C68 là **5-fold StratifiedKFold seed 42**; encoder seeds **42/137**. Các nhánh được full-refit với scale số vòng **1,25** rồi phối **70% full-refit + 30% fold-average ở logit từng pillar trước meta**. Meta có Platt calibration, logistic trên một logit để chỉnh thang, và centered residual stacker. Penalty chọn trong **15/30/50**; saved output cho thấy các fold đều chọn **15**. (Nguồn: C68 cell 2, 4, 18, 20, 22; artifact `received/artifacts/notebook_run_summary.json`; reports/38.)

Hệ số production được in trên các logit đã Platt-calibrate: GLM nền **−1,00634**, GLM8 **0,24680**, residual CB **0,63412**, residual LGB **0,53216**, residual XGB **0,20176**, standalone LGB **0,28693**, standalone CB **0,10417**, TabM **0,00000**. Đây là số làm tròn, không phải tỷ lệ phối xác suất và không đủ để tự tính lại C68 vì thiếu slope/intercept calibration đầy đủ. Hệ số nền âm có thể xuất hiện khi khai triển công thức residual; không có nghĩa xuất xác suất âm. (Nguồn: reports/38, bảng effective weights; source C68 cell 18, 22.)

**Giới hạn:** từ một weight TabM làm tròn gần 0 không xác định được hệ số chính xác; cũng chưa thể nói TabM tạo ra gain private. C68 có OOF được saved output báo khoảng **0,951198**, nhưng vector final tương thích chưa đủ để ghép và kiểm NB37. (Nguồn: reports/38, 64.)

<a id="features"></a>
### 6.4 Feature của M_rebuilt

#### Bước đọc dữ liệu và tạo khóa

M đọc train/test theo kiểu số, đồng thời đọc riêng các cột float theo chuỗi. Cách viết phần thập phân được giữ để tạo `rawdec`, lead digits và khóa phần lẻ. `build_all_keys` tạo **102 integer keys** trong lần FULL đã ghi: raw, digit và joint/three-way keys. Khóa là mã nhóm phục vụ TE/count, không phải 102 cột cuối của mọi mô hình. (Nguồn: NB37 ORIGINAL_CELLS[4,5]; source saved output và reports/69.)

Ví dụ khóa trong source: merchant×risk-score-bin, merchant×amount-bin, giờ×thứ, auth×CVV retry, merchant×card×transaction-count. Phép factorize khóa cơ bản lấy vocabulary từ toàn train và ánh xạ test chưa thấy vào OOV, mã “chưa biết”. Đây là xử lý không dùng nhãn; không nên mô tả nó thành vocabulary của từng outer-fit. Bảng thống kê có dùng nhãn về sau mới được xây trong scope training tương ứng. (Nguồn: ORIGINAL_CELLS[5], `_factorize_train_only`, `build_all_keys`.)

#### TE và pooling giữa các trường

`fit_transform_te_and_gen` làm M-estimate TE: lấy số gian lận của nhóm cộng prior có trọng số, chia cho số dòng cộng trọng số prior. Training nhận TE qua **5 inner blocks**, còn validation/test nhận map từ toàn phần outer-fit. `m_default=20`, `m_pair=50`; các khóa joint được smoothing mạnh hơn. Kết quả được chuyển sang logit và lưu float32. (Nguồn: ORIGINAL_CELLS[6].)

Pooling còn chia sẻ thông tin chữ số giữa các cột cùng độ chính xác: `POOL2` cho các cột hai số lẻ và `POOL1` cho các cột một số lẻ. Prior pooling có hệ số **50**, mức co về pooled rate **2.000** trong source. **[Suy luận]** Cách chia sẻ này tận dụng dấu vết chữ số tương tự giữa các trường và tránh ước lượng nhóm quá hiếm; repo có code thực hiện, nhưng không có ablation private riêng để chứng minh lý do này. (Nguồn: ORIGINAL_CELLS[6].)

#### KCNT, spline và hinge

KCNT là `log1p(count)` của mỗi khóa, với train trừ chính dòng và điều chỉnh theo cỡ reference. F01e dùng count có đủ số giá trị phân biệt, chuẩn hóa TE/count, spline bậc **3** với **10 knots** theo phân vị và hinge ở các phân vị **0,25/0,50/0,75** của một số TE. Các biến lệch phải được dùng `log1p` trước spline. (Nguồn: ORIGINAL_CELLS[6], `compute_kcnt`, `build_base_glm_design`, `add_hinges`.)

#### AUX: dự đoán đặc trưng để đo sự bất thường

Hai mục tiêu phụ là `velocity_score` và `log1p(amount_usd)`. Mỗi mục tiêu được dự đoán bằng LightGBMRegressor **200 cây, learning rate 0,05, 15 lá**, inner 5-fold, seed 42; cột đang được dự đoán bị bỏ khỏi input của regressor đó. Mỗi mục tiêu tạo prediction và residual, tổng **4 cột**. Thêm **6 group z-score** thành **10 AUX features**. Các regressors này không học fraud target. (Nguồn: ORIGINAL_CELLS[6,7].)

Sáu cặp group/value là merchant với amount/risk/velocity, auth với risk, channel với amount, device với velocity. Mean/std lấy từ outer-fit. **[Suy luận]** Chênh giữa giá trị thực và giá trị thường gặp trong ngữ cảnh có thể hữu ích khi cờ gian lận không bật, nhưng cần thí nghiệm riêng để quy gain cho AUX.

#### RealMLP và EBM có feature riêng

RealMLP giữ raw, tạo phần thập phân, floor-category của các biến số, tích thứ trong tuần với velocity, quantile bins và một số tổ hợp. Bins dùng risk-score **7**, hours **500/1.000**; TE riêng dùng `TargetEncoder(cv=5,smooth='auto')`. Các bước này fit trong outer-fit. (Nguồn: ORIGINAL_CELLS[6], `build_realmlp_df`; tên tương tác thực là `_day_x_velocity`.)

EBM dùng **34 feature**: 13 số, 6 cờ, 5 category và 10 digit columns. EBM **không dùng fraud TE** trong matrix input; 10 digit columns ở NB37 là `continuous`. Đổi chúng thành nominal là NB42 về sau và đã thất bại ở cấu hình thử đó, không phải cách champion hiện tại chạy. (Nguồn: ORIGINAL_CELLS[15]; reports/58.)

<a id="pillars"></a>
### 6.5 GLM hỗ trợ và bốn pillar cuối của M

| Mô hình | Siêu tham số chính | Input/vai trò | Nguồn NB37 cell 6 |
|---|---|---|---|
| **F01e Frontier GLM** | LogisticRegression C=0,05; Newton–Cholesky; tol=1e-8; max_iter=300 | Spline/OHE/TE/KCNT/hinge; tạo offset và có OOF riêng | ORIGINAL_CELLS[6,9] |
| **F02e residual XGBoost** | `binary:logistic`, hist, lossguide; 4 lá, max_depth=0; max_bin=512; lr=0,025; min_child_weight=5; subsample=0,8; colsample=0,5; lambda=2 | Raw, cat/digit codes, TE bỏ các tên `te__j*`, AUX; cộng vào GLM base_margin | ORIGINAL_CELLS[9] |
| **F03a standalone XGBoost** | `binary:logistic`, hist; depth=2; max_bin=512; lr=0,03; min_child_weight=5; subsample=0,9; colsample=0,85; lambda=5 | Raw/cat, toàn TE/gen, AUX và KCNT; không GLM offset | ORIGINAL_CELLS[11] |
| **F04c RealMLP** | Hidden 512/256/128; SiLU; n_epochs=3; n_ens=16; batch_size=288; lr=0,073; wd=0,038; dropout=0,05; val_fraction=0; early stopping tắt | DataFrame riêng, periodic embeddings và xử lý category/numeric | ORIGINAL_CELLS[13] |
| **F03b EBM** | max_bins=1.024; max_interaction_bins=64; interactions=30; outer_bags=4; inner_bags=0; lr=0,025; min_samples_leaf=50; max_leaves=3 | Cộng tác động biến/tương tác đôi, không fraud TE | ORIGINAL_CELLS[15] |

Đây là tham số FULL giữ nguyên source, không phải tham số smoke. Toàn bộ tham số RealMLP dài hơn bảng có trong ORIGINAL_CELLS[13], gồm các lịch learning rate/weight decay và embedding; bảng chỉ lấy các giá trị giúp hiểu kiến trúc.

**F01e không là pillar thứ năm của meta CORE4.** Nó là teacher/offset cho F02e. `CORE4_COLS=['F02e','F03a','F04c','F03b']` xác định đúng bốn đầu vào cuối. Vì vậy không đếm sơ đồ thành năm phiếu ngang nhau. (Nguồn: ORIGINAL_CELLS[17].)

<a id="oof"></a>
### 6.6 Cách tạo OOF, early stopping và full refit

M dùng 10-fold StratifiedKFold seed 2026; GLM/XGBoost bag qua encoder/model seeds **11/42/137**. RealMLP và EBM dùng seed **42+fold** trong CV và **2026** khi full-refit; không phải cả bốn pillar đều được fit ba seed giống nhau. (Nguồn: ORIGINAL_CELLS[3,4,9,11,13,15,19].)

Ở mỗi outer fold:

1. Tách `tr_i` và `va_i`; chỉ `tr_i` cung cấp fraud labels cho feature/model học.
2. Tạo AUX cho training/validation/test. Training AUX là prediction giữ ngoài của regressors phụ.
3. F01e học trên `tr_i` để dự đoán `va_i` và test. Để train F02e, GLM lại được cross-fit **3 inner folds** trong `tr_i`, tạo `z_tr_nested`; tránh dùng GLM in-sample margin làm nền training.
4. F02e/F03a tách khoảng **10%** positives và negatives trong `tr_i` cho early stopping; giới hạn lần lượt **4.000/5.000** boosting rounds, patience **150**. Sau chọn vòng, số vòng được nhân **10/9**, rồi fit lại cây trên toàn `tr_i`. F02e tối thiểu **50**, F03a tối thiểu **200** vòng trong FULL.
5. RealMLP và EBM dự đoán fold giữ ngoài; không chọn epoch RealMLP bằng `va_i` labels.
6. Điền OOF đúng vị trí `va_i`. GLM/XGB gộp seed/fold outputs trên logit; NN/EBM gộp test-fold outputs trên xác suất.

Nguồn toàn trình tự: ORIGINAL_CELLS[6,7,9,11,13,15]. Đây là mô tả code; giới hạn TE trước inner ES vẫn phải giữ như mục 9 của tổng quan.

Số vòng CV trung bình đã nhận là **348,2** cho F02e và **2.430,3** cho F03a. Full refit nhân thêm **10/9** vào số trung bình ấy; không coi 4.000/5.000 là số vòng cuối của mọi cây. Full refit tạo lại feature/nested GLM margin trên toàn train và dự đoán test; không đưa prediction full-refit trên chính train vào OOF. (Nguồn: `mldl_training_metrics.json`, `mean_it`; ORIGINAL_CELLS[19].)

### OOF được đánh giá ở cấp nào?

OOF từng base pillar đến từ outer-held predictions. Nhưng meta dùng lại một ma trận global base OOF cho tất cả meta folds. Do đó kết quả cuối `cv_blend_oof` là **legacy metaCV của M**, chưa fully nested toàn recipe. Nó cũng không đánh giá trực tiếp test recipe phối CV/full-refit. Không dùng test CSV, tương quan test hoặc prediction full-refit để lấp lỗ hổng này. (Nguồn: ORIGINAL_CELLS[17,19]; reports/40, 64.)

<a id="meta"></a>
### 6.7 Trọng số được học ở đâu, tỷ lệ nào được khóa?

#### Meta 1: residual decomposition

Đặt `b=z_F02e`, logit nền. M tối ưu:

```text
z_RD = b + Σ w_j × (z_j − b)
objective = mean binary logloss + 1e-4 × Σ w_j²
0 ≤ w_j ≤ 2,5
```

Mỗi meta fold học w từ các dòng meta-training rồi áp vào held fold. Test dùng trung bình weights các meta folds. Trường `F02e weight=0` trong metrics là vì cột chênh `z_F02e-b` bằng 0; F02e vẫn ở phần nền b. Từ weights làm tròn, hệ số khai triển của F02e khoảng **0,481806**, các hệ số còn lại **0,292500/0,117846/0,107848** cho F03a/RealMLP/EBM. Đây chỉ là một meta, không phải weights toàn champion. (Nguồn: ORIGINAL_CELLS[17]; `mldl_training_metrics.json`, trường `CORE4_ResDecomp_NonNeg.weights`.)

#### Meta 2: rank-logit logistic

**Empirical CDF (ECDF)** là bảng tỷ lệ các prediction tham chiếu nhỏ hơn hoặc bằng giá trị cần đánh giá, tức percentile thực nghiệm. M đổi prediction thành thứ hạng rồi logit, sau đó học LogisticRegression **C=0,01**, Newton–Cholesky. Map cho held/test query dựa trên meta-training reference, không dựa vào nhãn query. Training dùng average ranks, query dùng `ecdf_rlogit`; hai quy tắc có xử lý ties cụ thể trong source. (Nguồn: ORIGINAL_CELLS[17].)

CV-test rank meta được gộp qua các meta folds. Với full-refit endpoints, một rank meta được fit trên toàn base OOF và áp ECDF sang full-refit predictions. Do đó không thể lấy vài coefficient làm tròn rồi khôi phục nguyên byte output nếu thiếu reference arrays và intercept. (Nguồn: ORIGINAL_CELLS[19].)

#### Ba phép 50/50 và một phép 70/30

| Tỷ lệ | Thành phần | Thang và vị trí |
|---|---|---|
| C68: 70/30 | Full-refit / fold-average mỗi pillar | Logit, trước calibration/stacker C68 |
| M: 50/50 | Residual decomposition / rank-logit | Logit, trong từng nhánh CV hoặc refit |
| M: 50/50 | CV10 ensemble / full-refit ensemble | Logit, sau hai meta; tạo M_rebuilt |
| Champion: 50/50 | C68 / M_rebuilt | Logit, ngoài cùng; file có private 0,94882 |

Nguồn: source C68 cell 20, 22; NB37 ORIGINAL_CELLS[17,19]; NB37 cell 8. Chữ “CV10” chỉ ensemble từ mười fold, không phải private score hay một mô hình duy nhất.

### Có tối ưu trọng số blend ngoài cùng không?

**Không trong NB37.** Code khóa `BLEND_WEIGHTS=(0.75,0.50)`, số đầu là trọng số C68. Hồ sơ đề xuất chọn hai mức để thử vì hai pipeline khác cấu trúc và C68 đang là endpoint có private cao hơn. Đây là lý do nghiên cứu được ghi, không phải kết quả tối ưu có validation. Sau đó người dùng báo điểm và giữ 50/50 là tốt nhất đã đo. (Nguồn: reports/38; NB37 cell 8; reports/40.)

NB39 về sau thử học một scalar weight bằng BCE có regularization trên holdout cached, kết quả không qua gate. Nó không sửa ngược recipe NB37 đã đo. Một tỷ lệ học bằng BCE cũng không nhất thiết là tỷ lệ tối đa hóa ROC-AUC. (Nguồn: [reports/47_NB39_Holdout_Results_20261208.txt](../47_NB39_Holdout_Results_20261208.txt).)

<a id="export"></a>
### 6.8 Tạo và chọn file nộp

Code kiểm hai input có hai cột `id,is_fraud`, ID duy nhất và trùng tập sample, prediction hữu hạn trong `[0,1]`. Sau đó nó **căn chỉnh bằng ID**, tính blend rồi ghi theo thứ tự sample. Ghi qua file staging, đọc lại trước khi commit và ghi SHA; mặc định C68 được copy nguyên byte. “Atomic write” nghĩa là chỉ thay file đích khi dữ liệu staging đã viết hoàn tất, giảm nguy cơ dùng file nửa chừng. (Nguồn: NB37 cell 8, `aligned_probs`, `commit_outputs`, `export_blends`.)

| File FULL | Nghĩa đúng |
|---|---|
| `submission_c68_50_m50.csv` | File private cao nhất đã báo của NB37, 0,94882 |
| `submission_c68_75_m25.csv` | Thử nghiệm 75%C68/25%M, private 0,94880 |
| `submission_mldl_rebuilt.csv` | Endpoint M mới, chưa có điểm riêng |
| `submission_c68_original.csv` | C68 nguyên byte |
| `submission.csv` | Cùng C68 nguyên byte; không là file 50/50 |
| `mldl_oof_with_ids.csv` | `id,is_fraud,fold,mldl_cv_meta_pred`; OOF riêng M |
| `mldl_training_metrics.json` | Metrics base/meta/LOFO và drift CV/refit |
| `nb37_metrics.zip` | Gói đọc kết quả nhỏ hơn; không đủ cache để resume |
| `results_nb37.zip` | Gói recovery lớn để tiếp tục đúng bối cảnh |

Nguồn: NB37 cell 8; reports/37 handoff; reports/40. Không có bước tự submit. Chọn bài nộp và kiểm leaderboard là thao tác của chủ dự án.

<a id="cells"></a>
### 6.9 Đọc NB37 theo từng cell mà không bỏ tầng nhúng

| JSON cell NB37 | Nội dung và điều cần hiểu |
|---|---|
| 0 | Giới thiệu input, ratio, output và giới hạn ở lúc bàn giao; mô tả “private chưa biết” có trước báo cáo kết quả |
| 1 | Tiêu đề cấu hình |
| 2 | MODE, input paths, cài package, tối đa 60 main units và guard 8 giờ |
| 3 | Tiêu đề môi trường |
| 4 | Import nhẹ; xác định Kaggle; giới hạn thread local; chưa import training stack trong smoke |
| 5 | Tiêu đề source bất biến |
| 6 | `ORIGINAL_CELLS`, hash từng cell và bản pin wrapper; toàn logic M được nhúng ở đây |
| 7 | Tiêu đề kiểm input/cache/blend |
| 8 | SHA C68/source; kiểm source; `RunState`; environment/package preflight; resume; chạy M; xuất OOF/blend; summary/ZIP |
| 9 | Tiêu đề chạy |
| 10 | Wrapper hash và lời gọi `run_notebook()` |

Nguồn: [notebook gốc NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), toàn bộ 11 cell; bản đọc nhanh `_audit/nb37_wrapper.txt`.

| Cell nguồn trong `ORIGINAL_CELLS` | Nội dung |
|---|---|
| 1 | Comment hướng dẫn cài package; wrapper preflight xử lý thực tế |
| 3 | Imports training, cấu hình FULL/smoke của source, device, paths |
| 4 | Schema, helpers metric, đọc dữ liệu và canonical folds |
| 5 | Digit/raw/joint keys và pooling tokens |
| 6 | TE, count, GLM design, inner ES, AUX, RealMLP features |
| 7 | Tính/cached AUX theo fold |
| 9 | GLM, nested training offsets và F02e |
| 11 | F03a standalone XGBoost |
| 13 | RealMLP model và CV |
| 15 | EBM matrix/types/model và CV |
| 17 | Hai meta, phối, seed-7 meta audit và LOFO |
| 19 | Full refit, hai meta cho refit, phối CV/refit và xuất M |
| 21 | Biểu đồ fold metrics, correlation và drift CV/refit |
| 22 | Metrics JSON và lưu các vector OOF |

Wrapper chỉ thêm routing/budget/checkpoint theo contract; không cần học cách viết cache để hiểu mô hình, nhưng phải giữ nguyên source và hash khi tái chạy. Full runtime có **51 main units** và **81 numeric caches**; unit có thể gồm nhiều estimator fits. Hai số không có nghĩa cùng là số mô hình. (Nguồn: `run_summary.json`; reports/40.)
