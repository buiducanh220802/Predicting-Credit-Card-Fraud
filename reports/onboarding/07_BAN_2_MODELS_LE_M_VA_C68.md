# Bản 2 — Hiểu từng mô hình bên trong M và C68

Ngày đối chiếu: 12/12/2026. Bản này giải thích **từng bộ phận học gì, nhận đầu vào nào, tạo đầu ra gì và vì sao cần phân biệt nó với bộ phận bên cạnh**. Đọc phần A về M trước, rồi phần B về C68. Phần tham số và metric dùng để tra khi thuyết trình; không cần thuộc chúng ngay lần đầu.

Tất cả ví dụ giao dịch, quy tắc cây và xác suất **minh họa** là giả định để giải thích cơ chế. Chúng không được suy ra từ model đã fit và không phải bằng chứng rằng một dấu hiệu cụ thể gây gian lận. Số liệu thật được ghi rõ nguồn. Lý do chưa được ablation xác nhận sẽ ghi **[Suy luận]**.

Mục lục: [Cách đọc mã](#sources) · [Bức tranh chung](#map) · [A. M](#m) · [A1 GLM](#m-glm) · [A2 XGB phần dư](#m-offset) · [A3 XGB độc lập](#m-stand) · [A4 RealMLP](#m-nn) · [A5 EBM](#m-ebm) · [A6 AUX](#m-aux) · [A7 Phối M](#m-meta) · [B. C68](#c68) · [B1–2 GLM](#c-glm) · [B3–5 Cây phần dư](#c-res) · [B6–7 Cây độc lập](#c-stand) · [B8 TabM](#c-nn) · [B9 Mô hình phụ](#c-helpers) · [B10 Phối C68](#c-meta) · [Bảng kết quả](#scores) · [Câu nói để thuyết trình](#talk) · [Giới hạn và kiểm chứng](#checks).

<a id="sources"></a>
## Cách tìm đúng nguồn

- **M[n]** nghĩa là [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), JSON cell **6**, chuỗi `ORIGINAL_CELLS[n]`. Ví dụ M[9] chứa GLM và residual XGBoost. M được huấn luyện lại trong NB37.
- **C[n]** nghĩa là cell n của [notebook nguồn C68](../../outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb). C68 CSV được nạp có sẵn vào NB37; NB37 không huấn luyện lại C68.
- Cell đánh số từ **0**, có tính cả cell Markdown. Bản text đọc nhanh: [M](./_audit/deepdive_20261212/M_cells.txt), [C68](./_audit/deepdive_20261212/C68_cells.txt). Đây là bản trích mới được kiểm từ source thật.
- Metric M: [mldl_training_metrics.json](../../outputs/37_mldl_blend/received_20261208/mldl_training_metrics.json). Metric C68: [notebook_run_summary.json](../../outputs/champion94868_drive_audit_20261207/received/artifacts/notebook_run_summary.json). Các metric trong bản này được đọc từ artifact, không fit lại mô hình.

<a id="map"></a>
## Trước hết phân biệt ba cấp

**Feature** là một cột thông tin, ví dụ phần lẻ số tiền. **Model/pillar** là một bộ học từ nhiều cột để xuất một prediction. **Ensemble** phối nhiều prediction thành một prediction chung. Một nhóm feature gồm nhiều cột không phải nhiều mô hình fraud; một lần fit lại theo fold cũng không tạo ra một họ thuật toán mới.

| Trong hệ | M | C68 |
|---|---|---|
| Mô hình fraud xuất prediction đưa vào phối | 4: F02e, F03a, F04c, F03b | 8 tên trong `ACTIVE_PILLARS` |
| GLM nền/hỗ trợ | F01e tạo offset cho F02e, không vào CORE4 như cột thứ năm | GLM chính vừa là một pillar vừa tạo nền cho các residual learners; thêm một GLM 8-block |
| Mô hình tạo feature phụ | LightGBM regressors AUX | Ridge regressors behavioral surprise |
| Mô hình phối | Residual decomposition và rank-logit logistic | Platt từng pillar rồi centered residual stacker |

Nguồn: M[6,9,17]; C[8,12,18]. **Offset/base margin** là điểm nền trên thang logit để một learner học phần cộng/trừ thêm. **Logit(p)=ln(p/(1−p))**; **sigmoid(z)=1/(1+exp(−z))** đổi ngược về xác suất.

Ví dụ giao dịch T dùng xuyên suốt: số tiền **120,49 USD**, Online Retail, giờ **23**, **7** giao dịch trong 24 giờ, velocity **30**, CVV thử lại **2**, không dùng VPN. Đây mới là vài cột minh họa, chưa phải một dòng đầy đủ của schema thật.

<a id="m"></a>
## A. Các mô hình của M

```mermaid
flowchart TD
    D["Dữ liệu giao dịch"] --> F["Các bộ feature theo learner"]
    F --> G["F01e GLM nền"]
    G --> X["F02e XGB sửa nền"]
    F --> S["F03a XGB độc lập"]
    F --> N["F04c RealMLP"]
    F --> E["F03b EBM"]
    X --> P["Hai cách phối CORE4"]
    S --> P
    N --> P
    E --> P
    P --> O["Kết quả M"]
```

Các learner không nhận cùng một matrix. Việc chọn feature tương ứng được trình bày sâu trong [bản xử lý đầu vào](08_XU_LY_DU_LIEU_DAU_VAO_M_C68.md).

<a id="m-glm"></a>
### A1. F01e — Frontier GLM: tạo đánh giá nền

**Nó học gì?** Đây là logistic regression. Mô hình cộng các cột đã biến đổi với hệ số học được, tạo điểm z rồi dùng sigmoid thành p. Công thức khái quát:

```text
z = intercept + hệ_số_1 × feature_1 + ... + hệ_số_k × feature_k
p = sigmoid(z)
```

“Tuyến tính” ở đây là tuyến tính theo các feature đã tạo. Spline — các hàm cơ sở cong theo giá trị số — và hinge — cột có điểm gãy như max(0,x−k) — giúp quan hệ giữa số gốc và z có thể phi tuyến. Vì vậy không nên giải thích GLM này chỉ bằng “số tiền tăng một USD thì rủi ro luôn tăng đều”.

**Nhận gì?** Spline trên một số cột số/log, các biến đếm chuẩn hóa, one-hot cho category, flags, target encoding (TE: thống kê nhãn theo khóa), count features và hinge trên TE. **AUX không được ghép vào F01e** trong source này. Nó là một GLM nhiều feature đã thiết kế, không phải logistic chỉ có 24 cột gốc. (Nguồn: M[6], `build_base_glm_design`, `fit_predict_f01_glm`.)

**Xuất gì?** Logit cho validation/test; đồng thời có GLM prediction cho phần training được tạo qua inner crossfit để train F02e. Crossfit nghĩa là chia phần training thêm lần nữa để mỗi block nhận prediction do model chưa học block ấy tạo ra. (Nguồn: M[9].)

**Ví dụ:** giả sử F01e đánh giá T có p=4%. Khi ấy z≈−3,178. Đây là điểm xuất phát cho nhánh F02e. Chưa thể biết 4% đến từ từng cột bao nhiêu nếu không có model, hệ số và feature của đúng lần fit.

| Tham số FULL | Giá trị và cách hiểu |
|---|---|
| C | 0,05; tham số điều chỉnh mức phạt hệ số, nhỏ hơn thường phạt mạnh hơn trong cùng biểu diễn |
| solver | `newton-cholesky` |
| max_iter / tol | 300 / 1e-8 |
| Spline chính | degree=3, n_knots=10, knots=quantile |

Nguồn: M[6]. F01e có metric riêng để chẩn đoán nhưng không là cột thứ năm trong meta CORE4. **[Suy luận]** Việc dùng GLM làm nền cho phép cây sau tập trung vào hiệu chỉnh; không có nghĩa GLM là ground truth hoặc luôn ổn định hơn cây.

<a id="m-offset"></a>
### A2. F02e — XGBoost sửa nền GLM

**Nó học gì?** XGBoost huấn luyện nhiều cây nhỏ nối tiếp. Tổng đầu ra các cây cộng vào base margin GLM:

```text
z_F02e(T) = z_GLM(T) + tổng_hiệu_chỉnh_của_các_cây(T)
```

Các cây được tối ưu bằng binary logistic loss với nhãn 0/1 và base margin. Không phải code lấy y−p rồi fit một regressor bình thường. (Nguồn: M[9].)

**Nhận gì?** Các cột số/flags gốc, mã category, mã digit, TE/gen đã chọn, AUX; thêm GLM margin. F02e bỏ các cột TE có tên bắt đầu `te__j`, giữ các pooled `gen__...`. Tách này khác F03a. Category của hai XGB M đi vào matrix float32, không bật native categorical ở các lệnh DMatrix ấy. (Nguồn: M[9,11].)

**Ví dụ minh họa:** GLM cho T=4%; tổng hiệu chỉnh cây là +0,8 logit. Xác suất sau sửa là **8,486%**, không phải 4%+80 điểm phần trăm. Quy tắc giả định “CVV cao kết hợp hoạt động nhiều thì cộng điểm” chỉ để hình dung cây, không phải đường đi đã trích từ cây thật.

| Tham số FULL | Giá trị |
|---|---:|
| objective / tree_method | binary:logistic / hist |
| grow_policy / max_leaves / max_depth | lossguide / 4 / 0 |
| learning_rate / max_bin | 0,025 / 512 |
| min_child_weight | 5 |
| subsample / colsample_bytree | 0,8 / 0,5 |
| reg_lambda | 2 |

Nguồn: M[9]. `max_depth=0` ở recipe lossguide này không có nghĩa cây không có nhánh; giới hạn lá là cấu hình quan trọng để đọc ở đây.

**Chọn số cây:** tách khoảng 10% positives/negatives bên trong outer-fit làm early-stopping holdout, thử tối đa 4.000 vòng, patience 150, chọn vòng rồi nhân 10/9 và fit lại trên outer-fit. Số vòng trung bình đã lưu là **348,2**, không phải mọi model đều dùng 4.000 cây. Full refit nhân thêm 10/9 vào mean CV theo code. (Nguồn: M[6,9,19]; metrics M `mean_it`.)

**Điểm cần giải thích đúng:** GLM training margin được crossfit 3-fold, nhưng fraud TE được tạo trước khi tách inner early-stopping. Nhãn phần ES có thể ảnh hưởng feature của phần ES-training. Đây là hạn chế của kiểm chọn số vòng bên trong; giữ riêng với việc outer-held vẫn ở ngoài base fitting. (Nguồn: [reports/64](../64_Best_Version_Reanalysis_20261210.txt).)

<a id="m-stand"></a>
### A3. F03a — XGBoost đánh giá riêng

**Nó học gì?** Đây cũng là boosting cây, nhưng dự đoán trực tiếp từ feature mà không nhận F01e làm offset. Vì thế nó có cơ hội xây cách xếp hạng khác nhánh F02e.

**Nhận gì?** Raw số/flags, mã category, toàn TE/gen, AUX và KCNT (log-frequency của khóa). Đây là khác biệt cả về input và recipe, nên không thể quy mọi khác biệt F02e/F03a chỉ cho việc có/không offset. (Nguồn: M[11].)

**Ví dụ:** F03a có thể cho T=6% trong khi F02e cho 8,486%. Hai prediction bất đồng; meta sẽ học cách tận dụng chúng trên nhiều dòng có nhãn. Không có luật bắt buộc F03a phải tin hoặc sửa ý kiến GLM.

| Tham số FULL | Giá trị |
|---|---:|
| objective / tree_method | binary:logistic / hist |
| max_depth / max_bin | 2 / 512 |
| learning_rate / reg_lambda | 0,03 / 5 |
| min_child_weight | 5 |
| subsample / colsample_bytree | 0,9 / 0,85 |
| Tối đa vòng khi chọn ES / patience | 5.000 / 150 |

Nguồn: M[11]. Số vòng CV trung bình đã nhận **2.430,3**; FULL outer fit tối thiểu 200 vòng sau chọn/scale. Depth 2 nghĩa là mỗi cây nông; nhiều cây cộng lại vẫn có khả năng biểu diễn phong phú. **[Suy luận]** Nhánh độc lập có thể bổ sung sai khác cho nhánh offset, nhưng sự bổ trợ cần đo ở ensemble; AUC đơn lẻ chưa trả lời đủ.

<a id="m-nn"></a>
### A4. F04c — RealMLP: mạng neural cho bảng

**Nó học gì?** MLP là mạng nhiều lớp. Từng lớp biến đổi tổ hợp các giá trị đầu vào, dùng hàm phi tuyến, rồi tạo điểm phân loại. Nhiều hệ số được cập nhật cùng nhau bằng gradient. Khác với việc đọc một đường đi của cây, khó gán một quy tắc ngắn duy nhất cho mỗi prediction của mạng.

**Nhận gì?** Một DataFrame riêng gồm raw, phần thập phân, category từ floor của biến số, quantile bins, tổ hợp category và TE crossfit riêng. Không lấy nguyên matrix XGB rồi đổi tên learner. Pytabkit còn nhận pipeline transforms được cấu hình: one-hot, median center, robust scale, smooth clip, embedding và L2 normalization. (Nguồn: M[6,13].)

**Các khái niệm trong source:** embedding là một vector số học được cho category; periodic embedding dùng sin/cos để biểu diễn các biến đổi theo tần số; SiLU là hàm kích hoạt phi tuyến; dropout tạm bỏ bớt tín hiệu khi train để hạn chế phụ thuộc quá mức vào một số đường đi.

| Tham số FULL | Giá trị |
|---|---|
| hidden_sizes | [512,256,128] |
| act | silu |
| n_epochs / n_ens / batch_size | 3 / 16 / 288 |
| lr / wd / p_drop | 0,073 / 0,038 / 0,05 |
| val_fraction / use_early_stopping | 0 / False |
| embedding_size / max_one_hot_cat_size | 5 / 16 |
| plr_hidden_1 / plr_hidden_2 / plr_sigma | 16 / 8 / 0,75 |
| lr_sched / wd_sched | flat_anneal / cos_log_15 |

Nguồn: M[13]. Các tùy chọn còn lại nằm nguyên trong `make_realmlp`; bảng giữ các giá trị quan trọng để đọc kiến trúc, không thay tài liệu API bằng suy đoán cơ chế nội bộ thư viện.

**Ví dụ:** mạng cho T=9%. Nó có thể đã học tổ hợp nhiều feature, nhưng để chỉ ra chính xác feature nào khiến prediction tăng cần phân tích model đã fit. `n_ens=16` là cấu hình ensemble bên trong learner; không cộng thành 16 pillar độc lập ở meta CORE4. RealMLP không nhận GLM offset, dùng fixed 3 epochs và không chọn epoch theo nhãn outer validation. (Nguồn: M[13].)

<a id="m-ebm"></a>
### A5. F03b — EBM: cộng các hàm tác động

**Nó học gì?** EBM là Explainable Boosting Machine. Cách nhìn đơn giản là:

```text
z = intercept + f_số_tiền(x) + f_velocity(x) + ... + f_cặp(x_a,x_b)
```

Mỗi f được học từ dữ liệu. Ví dụ minh họa: f của số tiền có thể cao ở một số vùng và thấp ở vùng khác; một tương tác đôi có thể phụ thuộc đồng thời vào channel và auth. Đây không phải danh sách tương tác EBM thật đã chọn; source đặt số lượng tương tác rồi learner học các term.

**Nhận gì?** 34 cột: 13 số + 6 flags + 5 category + 10 digit codes. EBM không có fraud TE trong matrix đầu vào. Category/flags khai báo nominal; digit codes khai báo continuous. Đặc biệt, các digit inputs này được lấy từ `keys[...]` đã factorize theo thứ tự gặp, không luôn bằng chính giá trị 49 hay 4 của chữ số. **Continuous trên mã là cách source đã chạy**, chưa phải khẳng định mã có thứ tự nghiệp vụ. (Nguồn: M[5,9,15].)

| Tham số FULL | Giá trị |
|---|---:|
| max_bins / max_interaction_bins | 1.024 / 64 |
| interactions / outer_bags / inner_bags | 30 / 4 / 0 |
| learning_rate / min_samples_leaf / max_leaves | 0,025 / 50 / 3 |

Nguồn: M[3,15]. Bins là các khoảng/mức để học tác động; outer bags là các phần huấn luyện nội bộ của EBM, khác outer folds của toàn pipeline. M dùng seed 42+fold cho EBM CV, seed 2026 cho full refit.

**Giải thích được đến đâu?** Có thể xem các hàm tác động/term khi có fitted model. Chỉ từ prediction CSV và tên EBM chưa thể xuất chính xác lời giải thích từng giao dịch. NB42 về sau đổi toàn 10 digit columns sang nominal và không qua gate; biến thể đó không phải EBM champion NB37. (Nguồn: [reports/58](../58_NB42_FULL_Results_20261209.txt).)

<a id="m-aux"></a>
### A6. Các LightGBM regressor phụ của M

Chúng học dự đoán **velocity_score** và **log1p(amount_usd)**, không học nhãn fraud. Mỗi mục tiêu bỏ chính cột đó khỏi input, tạo prediction training bằng inner 5-fold. Có 200 vòng, 15 lá, lr=0,05, subsample=0,8, colsample_bytree=0,8, seed 42, thread giới hạn theo source. (Nguồn: M[6].)

Mỗi mục tiêu tạo hai cột: prediction và actual−prediction, tổng 4 cột. Ghép với 6 group z-scores thành **10 AUX columns**. Hai XGB nhận chúng, F01e/RealMLP/EBM không nhận khối này trong recipe đang phân tích. Một regressor phụ có thể được fit nhiều lần để tạo crossfit feature; không đếm những lần đó thành phiếu mới của ensemble fraud.

**Ví dụ:** regressor velocity cho T=18, actual=30, residual=12. Residual này mô tả độ khác thường so với một phép dự đoán; nó không tự là xác suất fraud và có thể là tín hiệu yếu hoặc vô ích nếu không được classifier khai thác.

<a id="m-meta"></a>
### A7. Các mô hình phối M và cách huấn luyện nhiều bản

**Residual decomposition** lấy z_F02e làm nền b và học các hệ số trên chênh lệch của từng pillar:

```text
z_RD = b + Σ w_j × (z_j−b)
loss = mean BCE + 1e-4 × Σ w_j²
0 ≤ w_j ≤ 2,5
```

Nguồn: M[17]. Hệ số F02e in 0 vì z_F02e−b=0; nền b vẫn tồn tại. Từ weights làm tròn đã nhận, hệ số khai triển F02e khoảng 0,481806, F03a 0,292500, RealMLP 0,117846, EBM 0,107848. Đây là một meta trong M, không là tỷ lệ của toàn NB37.

**Rank-logit logistic** dùng vị trí thứ hạng của prediction so với reference, đổi sang logit rồi fit logistic C=0,01. Query được map bằng empirical CDF của meta-training. Không thể tính thứ hạng đúng chỉ từ một giao dịch T; cần mảng tham chiếu. CV-test dùng các meta fits theo fold, còn refit-test có rank meta fit trên toàn base OOF. (Nguồn: M[17,19].)

Hai meta được phối logit 50/50. Với M-test, kết quả từ ensemble 10-fold và full-data refit lại được phối logit 50/50. GLM/XGB average seed/fold outputs trên logit, NN/EBM fold outputs trên xác suất. Các phép phối ở vị trí khác nhau không được hoán đổi tùy ý. (Nguồn: M[9,11,13,15,17,19].)

**Lịch CV:** StratifiedKFold 10-fold, shuffle, seed 2026; GLM/XGB có encoder/model seeds 11/42/137; NN/EBM seed 42+fold. OOF là prediction cho từng dòng train từ fit chưa học dòng đó. Meta hiện tái dùng global base OOF, nên metric metaCV chưa là fully nested validation toàn recipe. Xem cập nhật validation ở cuối bản này.

<a id="c68"></a>
## B. Các mô hình của C68

C68 có thể nhớ thành **2 GLM + 4 learner hiệu chỉnh + 2 cây độc lập**. Bốn learner hiệu chỉnh gồm CatBoost, LightGBM, XGBoost và TabM. “Tám pillar” là tám tên đầu ra trong `ACTIVE_PILLARS`; mỗi pillar còn có các bản theo fold và cấu hình. (Nguồn: C[12].)

```mermaid
flowchart TD
    D["Feature theo từng nhánh C68"] --> G["GLM chính: nền"]
    D --> G8["GLM 8-block bổ sung"]
    G --> CB["Residual CatBoost"]
    G --> LGB["Residual LightGBM"]
    G --> CAL["Hiệu chỉnh training margin"]
    CAL --> X["Residual XGBoost"]
    CAL --> N["Residual TabM16"]
    D --> CB
    D --> LGB
    D --> X
    D --> N
    D --> SL["Standalone LightGBM"]
    D --> SC["Standalone CatBoost"]
    G --> P["Hybrid mỗi pillar → Platt → residual stacker"]
    G8 --> P
    CB --> P
    LGB --> P
    X --> P
    N --> P
    SL --> P
    SC --> P
    P --> O["Một prediction C68"]
```

Sơ đồ rút gọn phần training margin. Khi query, residual XGB/TabM dùng margin GLM gốc theo code, không áp cùng training-margin calibrator. Chi tiết này được giữ riêng ở B5/B8 và phần giới hạn. (Nguồn: C[12].)

<a id="c-glm"></a>
### B1. `enh_dense_glm` — GLM chính của C68

**Vai trò:** vừa có prediction riêng để stack, vừa cung cấp offset cho các residual learners. Nó nhận toàn TE probabilities được đổi logit cùng dense design gồm spline, one-hot, thống kê số, Ridge surprise, atomic windows và group z-score. (Nguồn: C[8,10,12].)

**Cách học:** logistic regression có L2. TE logit và dense blocks được chuẩn hóa từ phần fit. C=0,0035. Nhánh GPU tự giải Newton–Cholesky FP64; nhánh CPU dùng LogisticRegression Newton–Cholesky, max_iter 80 / tol 1e-8. GPU xây Hessian theo block và có line search; các chi tiết đó là cách giải bài toán tối ưu, không phải các pillar mới. (Nguồn: C[10].)

**TE training:** mỗi block training nhận statistics từ các block khác qua crossfit 5-fold. Query nhận map từ toàn fit. Để train residual learners, GLM nền còn được crossfit thêm để tạo `z_enh_cf`; không lấy chính prediction in-sample của GLM làm margin training cho mọi dòng. (Nguồn: C[12].)

**Ví dụ:** GLM cho T=4%. Đây là logit nền. Một residual learner có thể điều chỉnh tăng, một learner khác có thể điều chỉnh giảm. Cuối cùng meta học cách kết hợp cả các prediction đã bao gồm nền đó.

### B2. `glm_8block_c004` — GLM với cách crossfit khác

Giữ cùng loại dense design và họ logistic, C đổi thành **0,0040**, training TE dùng **8 blocks**. Một training block nhận map từ 7/8 phần còn lại, so với 4/5 ở GLM chính. Hai GLM vì vậy có thể tạo prediction hơi khác nhau ngay cả khi cùng cột dữ liệu. Query đều dùng map full-fit `app_probs` trong code. (Nguồn: C[12], `fit_probs8`.)

**[Suy luận]** Nhiều dữ liệu hơn cho map training có thể giảm một loại nhiễu encoding; điều đó chưa bảo đảm tăng tổng quát hóa. Chênh lệch không chỉ là 8 so với 5 vì C cũng đổi. GLM này vào stack như pillar bổ sung; **không thay GLM nền** cho bốn residual learners.

<a id="c-res"></a>
### B3. `enh_prunedte_res_cb` — CatBoost sửa nền

Nó nhận `X_pr`: raw/digit/domain, surprise, count/atomic, group z-score và TE đã lọc. “Pruned TE” ở đây là chọn trước subset cột bằng index trong source, không phải CatBoost tự bỏ model có điểm kém.

Pool training có `baseline=z_enh_cf`; query Pool có baseline từ GLM dự đoán query. Classifier học binary Logloss trên nền đó. **Category được chuyển sang `.cat.codes` rồi matrix float32**, không truyền `cat_features` cho CatBoost trong C68 này. Vì thế không nên mô tả pillar này là thí nghiệm native-categorical/Ordered-TS giống NB14 chỉ từ tên CatBoost. (Nguồn: C[12], `_to_cb_float32`, `m_cb.fit`.)

| Cấu hình | arch0 | arch1 |
|---|---:|---:|
| depth | 4 | 5 |
| rounds cơ sở | 480 | 400 |
| learning_rate | 0,028 | 0,028 |
| l2_leaf_reg | 20 | 25 |
| border_count | 128 | 128 |

Nguồn: C[12]. Full-refit rounds theo `round(base×scale_mult)`, production scale 1,25. Các giá trị ở bảng là base CV rounds, không early-stopping maxima.

**Ví dụ minh họa:** CatBoost có thể cho T=6% sau sửa nền 4%. Với model đã fit mới biết cây nào/đặc trưng nào tạo phần sửa đó. Cây đối xứng thường dùng cùng điều kiện tách ở cùng tầng; source không thay recipe bằng một bộ quy tắc nghiệp vụ do người viết đặt tay.

### B4. `enh_prunedte_res_lgb` — LightGBM sửa nền

Nhận `X_pr` giống nhóm feature residual CatBoost, nhưng giữ DataFrame category và khai báo `categorical_feature=CATS`. Training LightGBM nhận `init_score=z_enh_cf`; khi predict source lấy raw tree score rồi **cộng GLM query margin**. Đây là điểm dễ bỏ sót nếu tự đọc `predict` như xác suất hoàn chỉnh. (Nguồn: C[12].)

| Tham số | arch0 / arch1 hoặc giá trị chung |
|---|---|
| num_leaves | 4 / 6 |
| rounds cơ sở | 440 / 330 |
| learning_rate | 0,024 |
| min_child_samples / lambda_l2 | 160 / 22 |
| feature_fraction / bagging_fraction / bagging_freq | 0,45 / 0,8 / 1 |
| max_bin | 255 |

Nguồn: C[12]. LightGBM và CatBoost có cách xây cây khác nhau, nhưng không được mặc định sai số của chúng độc lập. **[Suy luận]** Hai learner có thể sửa những vùng khác nhau; cần nhìn ensemble/ablation để đo.

### B5. `cal_zerote_res_xgb` — XGBoost với feature không fraud TE

Pillar nhận `X_zt`: có raw/digit/domain, surprise, atomic không nhãn, group z-score, category và log-frequency. Matrix **không ghép trực tiếp fraud TE hoặc supervised neighbor-window TE**. (Nguồn: C[12].)

Tuy nhiên offset GLM là một prediction học nhãn. “Zero-TE” mô tả **matrix feature của cây**, không có nghĩa toàn pipeline không dùng nhãn hoặc không phụ thuộc TE ở teacher GLM.

| Tham số | Giá trị |
|---|---:|
| objective / tree_method | binary:logistic / hist |
| grow_policy / max_leaves / max_depth | lossguide / 6 / 0 |
| rounds cơ sở / learning_rate | 195 / 0,025 |
| min_child_weight / reg_lambda | 35 / 30 |
| subsample / colsample_bytree | 0,8 / 0,55 |
| max_bin / max_cat_to_onehot | 256 / 1 |
| native categorical | enable_categorical=True |

Nguồn: C[12]. `pl_cf` logistic C = 1000 được fit từ crossfitted GLM margin và y_fit, tạo training `z_cf_cal`. Cây train với margin này nhưng query dùng **raw `z_enh_evals`**. Đây là train/query mismatch có trong source; chưa có chứng cứ quy toàn bộ gain/giảm cho nó, và bản giải thích không tự sửa model đã đo.

<a id="c-stand"></a>
### B6. `stand_lgb_ms` — LightGBM tự tạo đánh giá

Học trực tiếp fraud từ `X_pr_stand`, không nhận GLM init_score. Nó dùng nhóm feature nền, surprise, atomic, count và pruned TE. **Không có GZ block** trong standalone matrix, khác residual matrix. `ms` ở tên nhánh gắn với multi-scale thống kê/recipe; không dùng tên ấy để đếm số model đã fit. (Nguồn: C[12].)

| Tham số | Giá trị |
|---|---:|
| num_leaves | 4 / 6 theo arch |
| rounds cơ sở | 2.200 / 1.650 |
| learning_rate / lambda_l2 | 0,03 / 5 |
| min_child_samples | 120 |
| feature_fraction / bagging_fraction / bagging_freq | 0,45 / 0,8 / 1 |
| max_bin | 255 |

Nguồn: C[12]. Giữ category dtype và khai báo CATS. Prediction raw_score là logit của toàn standalone learner; không cộng GLM lần nữa. **[Suy luận]** Learner tự học có thể tìm điểm tốt mà offset learners ít điều chỉnh vì đã bám nền; cần kiểm bằng ablation, không suy chỉ từ chữ standalone.

### B7. `stand_cb_ms` — CatBoost tự tạo đánh giá

Nhận phiên bản float32 của `X_pr_stand`, không baseline GLM. Category tiếp tục là mã số `.cat.codes`, không native cat_features ở lệnh fit. Nó khác residual CatBoost về offset, matrix, độ sâu, rounds, mức phạt và seed offset, nên không diễn giải so sánh hai pillar như ablation chỉ có một yếu tố. (Nguồn: C[12].)

| Tham số | arch0 / arch1 hoặc giá trị chung |
|---|---|
| depth | 5 / 6 |
| rounds cơ sở | 1.800 / 1.450 |
| learning_rate | 0,035 |
| l2_leaf_reg | 15 / 18 |
| border_count | 128 |

Nguồn: C[12]. Riêng nhánh này có round scale `1+0,60×(scale_mult−1)`; với production scale_mult = 1,25, round multiplier là 1,15. Các cây khác dùng scale trực tiếp. Do đó câu “mọi vòng C68 đều tăng 25%” không mô tả đúng source.

<a id="c-nn"></a>
### B8. `enh_res_tabm16` — mạng 16 head học phần sửa

**Khác RealMLP thế nào?** Đây là mạng tự định nghĩa bằng PyTorch trong C68, nhận numeric matrix `X_pr_f_np` và GLM margin, học residual. RealMLP của M là learner standalone theo thư viện, feature riêng. Hai mạng không thay thế tên cho nhau.

**Chuỗi tính toán:** StandardScaler fit trên X_pr, clip về [−10, 10]; mỗi input được mở rộng thành giá trị gốc cùng sin/cos có tần số học được; projection vào hidden; hai residual blocks dùng LayerNorm/SiLU/dropout; 16 head sinh 16 phần sửa. Các head chia sẻ các ma trận trọng số lớn và có hệ số nhân riêng, không phải 16 mạng hoàn toàn độc lập. (Nguồn: C[10].)

| Tham số/chi tiết | Giá trị |
|---|---|
| heads / hidden width | 16 / 192 hoặc 224 |
| epochs / batch_size | 9 / 4.096 |
| dropout | 0,15 |
| optimizer / lr / weight_decay | AdamW / 1,8e-3 / 2e-3 |
| schedule | CosineAnnealingLR, eta_min = 1e-4 |
| loss | BCEWithLogits(z_base+dz,y) +1e-4×mean(dz²) |
| Đầu projection residual | head_w và head_b khởi tạo 0 |

Nguồn: C[10,12]. Head ban đầu sinh dz=0, nên output bắt đầu ở GLM baseline tương ứng. Giả sử baseline 4%, residual 0 thì xác suất vẫn 4%. Mạng có thể học hiệu chỉnh dương/âm, không bị bắt buộc phải tăng rủi ro.

**Cách average thật:** mỗi epoch cuối, source sigmoid từng `z_base+dz_head`, average xác suất giữa 16 heads, đổi kết quả sang logit rồi cộng vào `swa_preds`. Sau đó average logit qua **ba epoch cuối**. Biến/source prose có dùng chữ SWA, nhưng code **không average model weights**. Câu mô tả cũ “trung bình trọng số epoch cuối” cần đọc lại theo triển khai này. (Nguồn: C[10], `p_mean`, `swa_preds`, `swa_count`.)

**Training/query:** train dùng `z_cf_cal`, query cộng raw GLM eval margin, cùng lưu ý B5. **Đóng góp thực tế:** artifact production weight TabM in 0,00000, LOPO delta in 0. Không đủ để quy private gain cho TabM; cũng không đủ precision để nói hệ số chưa làm tròn chính xác bằng 0. (Nguồn: C[12]; summary C68.)

<a id="c-helpers"></a>
### B9. Các Ridge regressors phụ của C68

C68 fit 5 Ridge regressors cho các mục tiêu: velocity, merchant risk, log-amount, log-hours và log-balance. Mỗi regressor dùng bốn targets còn lại, numeric/flags và one-hot context, chuẩn hóa rồi fit Ridge alpha = 100. Feature xuất là actual−predicted cho từng target, tổng 5 surprise columns. (Nguồn: C[8], `fit_behavioral_surprise`.)

Ridge ở đây học cột predictor quan sát được, không trực tiếp học fraud. Khác AUX của M, training residual trong C68 này là **in-sample của regressor phụ**, không crossfit 5-fold; outer query chỉ áp regressor fit trên outer-fit. Không coi hai cơ chế này giống hệt nhau hoặc mô tả Ridge đã có OOF riêng khi source không làm vậy.

Ví dụ minh họa: Ridge dự đoán velocity 18, actual 30, surprise 12. Ý nghĩa là khác với quan hệ mà Ridge học trong reference, không tự chứng minh giao dịch gian lận.

<a id="c-meta"></a>
### B10. Từ tám pillar thành một prediction C68

**Bước 1: mỗi pillar có CV và full-refit prediction.** C68 canonical CV 5-fold / seed 42; encoder base seeds 42/137 đồng thời đi với arch 0 / arch 1. Trong CV, actual bundle seed là base+fold; production base+900. Các arch chọn depth/lá/rounds/hidden khác nhau, nên không gọi đây là thuần thay seed. (Nguồn: C[2,12,14,20].)

**Bước 2: với test, phối mỗi pillar: 70% full refit + 30% fold-average trên logit.** Phối xảy ra trước Platt/stacker. Nhánh standalone CB có scale rounds riêng; mạng vẫn 9 epochs. (Nguồn: C[12,20,22].)

**Bước 3: Platt calibration từng pillar.** Fit LogisticRegression C = 10 từ pillar logit sang y trên scope meta-training, tạo calibrated logit. Mục đích thao tác là chỉnh slope/intercept của thang prediction; AUC riêng có thể không đổi nếu thứ tự giữ nguyên nhưng scale ảnh hưởng khi phối. (Nguồn: C[18].)

**Bước 4: centered residual stacker.** Gọi z0 là calibrated logit của GLM chính. Source fit:

```text
z_C68 = w0×z0 + Σ beta_j×(z_j_cal−z0)
0,5 ≤ w0 ≤ 1,5; 0 ≤ beta_j ≤ 1
```

Loss là tổng binary logloss cộng penalty co về w0 = 1, beta = 0. Penalty chọn 15/30/50 bằng inner-meta 4-fold; saved artifact các outer folds đều chọn 15. Đó là chọn ở tầng meta dùng lại base OOF, không fully nested cả feature/base pipeline. (Nguồn: C[18]; summary C68.)

**Ví dụ thu nhỏ, không phải weights thật:** GLM=4%, LGB=8%, CB=6%; bỏ các pillar khác để nhìn phép tính, đặt w0 = 1, beta_LGB = 0,3 và beta_CB = 0,2, không Platt đổi scale. Khi ấy z=z0+0,3(zLGB−z0)+0,2(zCB−z0), p≈**5,355%**. Cùng dự đoán nền, mỗi model góp phần chênh; đây không phải chia đều 8 xác suất.

Khi khai triển công thức, coefficient của anchor là w0−Σbeta. Nó có thể âm dù mọi beta≥0. Hệ số production **−1,00634** cho GLM là coefficient trên logits đã calibration, không phải tỷ lệ probability âm. Thiếu Platt slopes/intercepts và coefficient đủ precision thì không khôi phục C68 exact từ bảng weights làm tròn. (Nguồn: C[18]; summary C68.)

<a id="scores"></a>
## C. Điểm thật của các pillar: dùng để chẩn đoán

| M: artifact lần NB37 | OOF AUC, làm tròn |
|---|---:|
| F01e GLM hỗ trợ | 0,951297 |
| F02e residual XGB | 0,951340 |
| F03a standalone XGB | 0,951131 |
| F04c RealMLP | 0,950597 |
| F03b EBM | 0,949451 |
| Hai meta phối 50/50 | 0,951774 |

Nguồn: metrics M ở đầu bản. Số đầy đủ của M meta OOF trong [run_summary.json](../../outputs/37_mldl_blend/received_20261208/run_summary.json) là 0,9517736692000698. LOFO — bỏ một family rồi fit meta lại — ghi contribution khoảng 195/126/47/23 ppm tương ứng F02e/F03a/RealMLP/EBM. Đây là chẩn đoán M legacy metaCV, không là contribution private; bỏ F02e còn đổi anchor. Không so hai metric khác protocol để kết luận kiến trúc thắng.

| C68: artifact nguồn | OOF AUC, làm tròn | Production coefficient, làm tròn |
|---|---:|---:|
| enh_dense_glm | 0,950800 | −1,00634 |
| glm_8block_c004 | 0,950806 | 0,24680 |
| enh_prunedte_res_cb | 0,950948 | 0,63412 |
| enh_prunedte_res_lgb | 0,951067 | 0,53216 |
| cal_zerote_res_xgb | 0,950889 | 0,20176 |
| stand_lgb_ms | 0,950637 | 0,28693 |
| stand_cb_ms | 0,949367 | 0,10417 |
| enh_res_tabm16 | 0,950721 | 0,00000 |
| C68 meta | 0,951198 | Không phải tổng trọng số xác suất |

Nguồn: summary C68 `pillar_oof_table`, `production_meta_weights`, `final_nested_oof_metrics`. Tên `final_nested_oof_metrics` là tên artifact, không chứng minh toàn pipeline nested. Bảng coefficient không thể đọc như tỷ lệ đóng góp của từng model vào mỗi giao dịch. Một model AUC riêng thấp vẫn có thể bổ sung khi stack, ví dụ standalone LGB có LOPO contribution được lưu; chưa có ablation private cô lập từng pillar.

<a id="talk"></a>
## D. Cách kể lại mà vẫn giữ đúng cấu trúc

**M trong một đoạn:** “M dùng GLM tạo điểm nền cho một XGBoost học phần sửa. Cùng với nhánh ấy, XGBoost độc lập, RealMLP và EBM tạo bốn prediction cuối. Hai cách phối học từ các prediction này; kết quả CV và full refit lại được phối để tạo M.”

**C68 trong một đoạn:** “C68 đặt một GLM làm nền, thêm một GLM với cách encoding khác. CatBoost, LightGBM, XGBoost và một mạng nhiều head học phần hiệu chỉnh; hai cây khác tự đánh giá. Các pillar được phối CV/refit, hiệu chuẩn thang điểm rồi đưa qua mô hình phối có regularization.”

**Tầng ngoài của NB37:** “NB37 lấy CSV C68 đã có, huấn luyện lại M và phối hai prediction trên logit. 50/50 là tỷ lệ giữa hai đầu ra nhóm; nó không chia đều tất cả mô hình lẻ.” (Nguồn: NB37 cell 8.)

Những hiểu nhầm cần tránh: F01e là pillar thứ năm; C68 có EBM; mọi CatBoost ở đây dùng category native; zero-TE là không có teacher học nhãn; TabM averages weights; mọi pillar có cùng matrix; hệ số âm đồng nghĩa xác suất âm; weight 0 in ra đồng nghĩa đã chứng minh model vô ích.

<a id="checks"></a>
## E. Giới hạn và kiểm chứng của bản này

Bản này đối chiếu source/metrics, không fit learner, không thực thi source nhận từ ZIP và không submit. Các phép tính ví dụ được kiểm bằng Python toán học thuần, ghi trong [source_facts.json](./_audit/deepdive_20261212/source_facts.json). Bản này không bổ sung kết quả thuật toán mới.

Thông tin validation mới nhất đã đọc: **NB44 outer fold 0 đã hoàn tất**, có cặp C68/M và blend 50/50 trên 139.992 held-out ID; toàn bộ 5 outer folds vẫn chưa hoàn tất. Vì vậy các mô tả cũ “chưa có M query ở outer fold 0” không còn là trạng thái mới nhất. Các giới hạn global base OOF ở source M/C68 vẫn phải được trình bày khi dẫn metric nội bộ. (Nguồn: [reports/71](../71_NB44_Outer0_Results_20261212.txt).)

Điểm leaderboard cập nhật được ghi ở [reports/70](../70_ML_Reports_Critical_Review_20261211.md): NB37 private 0,94893 / public 0,95240 theo chủ dự án xác nhận. Chúng không là điểm riêng từng pillar, không chuyển thành OOF của bảng trên và không đủ để xác định pillar nào gây gain.

Rà tài liệu/nguồn/tham số và links được lưu trong [document_verification.json](./_audit/deepdive_20261212/document_verification.json). Có các điểm source cần ghi đúng dù tên gọi dễ gây hiểu khác: CatBoost numeric codes; average predictions ở TabM; M/C68 precision và feature matrix khác nhau; calibrator training/query chưa đối xứng. Bản này mô tả chúng, không sửa notebook/CSV đã được đo.
