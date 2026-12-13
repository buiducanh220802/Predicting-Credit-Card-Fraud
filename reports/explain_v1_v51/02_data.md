# Dữ liệu, feature và các lớp chia fold

Mục lục: [Hồ sơ dữ liệu](#profile) · [Ý nghĩa cột](#columns) · [Feature qua các bản](#features) ·
[Encoding bằng ví dụ](#encoding) · [Fold và leakage](#fold) · [Tái lập](#replay).

Đọc cùng [tổng quan](01_overview.md), [cơ chế mô hình](03_models.md) và [kiểm chứng](99_verification_log.md).
Ở đây feature là biến đầu vào, target là nhãn; fit là học tham số từ phần dữ liệu được phép,
transform/predict là áp quy tắc đã học lên dữ liệu khác.

<a id="profile"></a>
## Hồ sơ dữ liệu được đọc lại

**[Sự thật từ repo]** Bảng dưới tính trực tiếp từ các CSV hiện tại bằng script chỉ đọc,
không fit mô hình. Nguồn: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`;
[_evidence/collect_full_facts.py](_evidence/collect_full_facts.py) và
[_evidence/full/facts.json](_evidence/full/facts.json), `data_profiles`.

| File | Số dòng | Số cột tính cả ID/target | ID | Thiếu dữ liệu; trùng ID |
|---|---:|---:|---|---|
| train.csv | 699.960 | 26 | 0–699.959 | 0 missing cells; 0 trùng |
| test.csv | 299.984 | 25 | 699.960–999.943 | 0 missing cells; 0 trùng |
| sample_submission.csv | 299.984 | 2 | Cùng miền ID test | 0 missing cells; 0 trùng |

**[Sự thật từ repo]** Train có **11.689 positive /688.271 negative**, prior khoảng **1,6700%**.
Năm categorical có số mức trong train lần lượt **12/5/5/5/8** cho merchant/card/auth/channel/device.
Nguồn: cùng `facts.json`, `data_profiles.train.csv`. ID duy nhất chưa chứng minh không có các
giao dịch trùng nội dung: lượt này kiểm duplicate ID, không tuyên bố đã kiểm mọi kiểu duplicate.

**[Kiến thức nền]** Với fraud hiếm, một classifier luôn báo “hợp lệ” có thể có accuracy cao
nhưng không xếp được giao dịch đáng ngờ. Vì vậy accuracy không phải metric chính ở đây.
Không có missing trong file đang đọc giúp đơn giản hóa xử lý; nó không bảo đảm dữ liệu mới
trong vận hành sẽ luôn đầy đủ.

**[Sự thật từ repo]** Không thấy class_weight/scale_pos_weight hoặc SMOTE trong các fit chính
V1/V3/V5.1 đang phân tích. Target encoding và prior dùng phân phối nhãn quan sát. Nguồn:
V1 notebook gốc cells12,14,16; V3 cells9,11,13,15; V5.1 cell10, các constructor/params.
Không suy ra rằng resampling luôn không có ích; chỉ xác định recipe hiện có.

<a id="columns"></a>
## Ý nghĩa các cột và cách sử dụng

**[Sự thật từ repo]** Tên và nhóm cột được khai báo trong `references/V5_01_Full_Refit.ipynb`,
cell5, và V1 notebook cell6. **[Suy luận]** Các diễn giải nghiệp vụ ở bảng là cách hiểu từ tên
cột, chưa phải một data dictionary bên phát hành xác nhận đơn vị/nguồn đo của mọi score.

| Cột/nhóm | Diễn giải để trình bày | Cách nhìn trong mô hình |
|---|---|---|
| amount_usd | Số tiền USD | Raw, log1p, exact/digit, tương đối theo merchant |
| account_balance_usd | Số dư tài khoản | Raw, log1p, key và frequency |
| hours_since_last_txn | Thời gian từ giao dịch trước theo giờ | Raw, log1p, key chữ số |
| distance_from_home_km | Khoảng cách tới nhà theo km | Raw, spline/key/frequency tùy bản |
| velocity_score, merchant_risk_score | Score hành vi và merchant | Raw, linear, spline, exact/digit |
| txn_count_last_24h, cvv_retry_count, prior_disputes | Số hoạt động, thử CVV, tranh chấp | Count và TE; một số tương tác |
| customer_age, card_age_months | Tuổi khách hàng và tuổi thẻ | Count, spline, bucket tuổi ở A4 |
| day_of_week, time_of_day_hour | Thời điểm | Count/raw/TE; không tự nhận đã dùng mã chu kỳ |
| merchant_category, card_type, auth_method, channel, device_type | Các ngữ cảnh phân loại | One-hot, native category và TE |
| is_foreign_transaction, is_new_merchant | Giao dịch nước ngoài, merchant mới | Raw flags, tổng cờ, khóa tổ hợp tùy bản |
| used_vpn, ip_country_mismatch | Dùng VPN, quốc gia IP không khớp | Raw flags, tổng cờ, khóa tổ hợp tùy bản |
| billing_shipping_mismatch, is_ai_generated_scam_attempt | Địa chỉ thanh toán/giao hàng không khớp, cờ hành vi lừa đảo do AI | Raw flags, tổng cờ, khóa tổ hợp tùy bản |
| id | Khóa nhận diện dòng | Loại khỏi X; dùng ghép và xuất CSV |
| is_fraud | Nhãn nhị phân | Chỉ dùng y của train đúng phạm vi fit |

**[Kiến thức nền]** One-hot encoding tạo cờ cho từng category, tránh biến mã category thành
thứ tự giả. Frequency/count cho biết giá trị phổ biến đến đâu, không dùng nhãn. Target
encoding (TE) dùng tỷ lệ nhãn theo nhóm, nên cần giới hạn phần nhãn được phép biết.

<a id="features"></a>
## V1 → V3 → V5.1 thay đổi xử lý gì?

**[Sự thật từ repo]** So sánh sau đọc code, không gộp mọi khác biệt thành “làm sạch tốt hơn”.
Nguồn: V1 cells6,12,14,16; V3 cells4,6,9,11; V5.1 cells5,7,8,12.

| Thành phần | V1 | V3 | V5.1 so với V3 |
|---|---|---|---|
| Kiểu dữ liệu | Numeric float32 cho raw cây; key GLM lấy từ CSV/string | Round sau cast float64 khi tạo khóa decimal; raw compact types | Giữ helper feature chính của V3 |
| Key cho cây | 24 exact +12 int/dec =36 khóa | 93 khóa khi đủ điều kiện lead; không phải mọi khóa đều là cột cây | Giữ key recipe; fit bảng thống kê trên all train ở lần cuối |
| Feature cây | 24 raw +36 TE =60 cột | 69 cột: thêm merchant-relative, bin frequency, lead2 | Giữ 69; không tự thêm feature mới |
| GLM | Linear/log/flags/OHE, TE và spline merchant risk | Dual spline risk/velocity và nhóm còn lại; A3/A4 riêng | Fit lại A3/A4 trên toàn train; giữ specification |
| Spline fit | Fit trên MRS ghép train+test trước outer CV | Knots fit trong từng GLM `fit_rows` | Full fit được dùng toàn train, apply test |
| Frequency | Fit count trên outer train; unseen fill1 | Count/frequency theo fit rows, thêm group-relative | Bảng full train lớn hơn bảng trong CV |
| Dữ liệu ngoài | Không có trong luồng chính | Không có trong luồng chính | Không có trong TASK refit; V5.3 là nhánh khác |

**[Sự thật từ repo]** Các con số key/cột trên có nguồn riêng: V1 cell6 và cell14; V3 cell6,
cell11; V5.1 cells7–8. Khối GLM A3/A4 trong run V3 được metadata ghi **209/248** cột; mẫu
smoke trước chỉ suy ra **208/247** vì category quan sát khác. Nguồn:
`C:/Users/ADMIN/Downloads/research_v3.zip::research_v3/checkpoints/A3_GLM_Bag5_meta.json`,
`A4_GLM_Lead2Slim_Bag5_meta.json`, `meta.n_cols`; `outputs/v51_model_analysis_20261212/smoke_preprocessing_evidence.json`.
Không gọi một số chiều GLM là cố định với mọi subset dữ liệu.

**[Kiến thức nền]** Một key là nhóm giá trị, chưa phải cột feature cuối. Từ 123,45 có thể lấy
phần nguyên 123, phần lẻ 45 hoặc chữ số cuối 5. Cách nhìn này cho thuật toán một lối đi ngắn
để học quan hệ mà raw threshold khó bắt. Nó không tạo thêm thông tin ngoài giá trị gốc.

**[Suy luận]** Tần suất lặp và dấu vết làm tròn có thể giúp dữ liệu này, nhưng rất nhạy với
phân phối nguồn. Markdown V1 gọi đích danh CTGAN/Gaussian copula; **⚠️ KHÔNG TÌM THẤY bằng
chứng xác định generator đó**. Chỉ nên nói có các pattern lượng tử/lặp được ghi trong EDA.
Nguồn cho phát biểu cần thận trọng: V1 cell0; `V3_RESEARCH_STATE_original.md`, Diagnostics.

<a id="encoding"></a>
## TE, smoothing và các biến ngữ cảnh

**[Kiến thức nền]** Với nhóm k có n dòng, s positive và prior p0, m-estimate là
`p_k=(s+αp0)/(n+α)`, sau đó lấy `logit(p_k)=ln(p_k/(1-p_k))`. Alpha tương đương sức nặng
của prior. Nhóm hiếm được co nhiều; nhóm chưa thấy quay về prior. Đây là một ước lượng,
không phải bảng “sự thật chắc chắn” cho từng merchant/số tiền.

**[Sự thật từ repo]** V1 cây dùng α=100 cho int/dec, α=20 cho exact; V1 GLM dùng
`TargetEncoder(smooth=50, cv=5)` rồi clip probability ở 1e-4 trước logit. V3 cây giữ
int/dec α100/exact α20, thêm lead2 α50; V3 GLM exact continuous α50 và phần còn lại α30.
Nguồn: V1 cells12,14,16; V3 cells9,11; V5.1 cells7–8.

**[Kiến thức nền]** Ví dụ tự tạo: prior=0,02, nhóm có 2 dòng và 1 fraud; α=50 cho
`(1+50×0,02)/(2+50)=0,03846`, thay vì tin tỷ lệ thô 50%. Khi tạo TE cho dòng train, phải
loại nhãn dòng đó và thường cả nhóm cross-fit chứa nó khỏi count, positive và prior.

**[Sự thật từ repo]** Encoder V3/V5.1 bỏ cả inner group rồi tính lại prior. Kiểm tra helper
trước đây đổi nhãn của một nhóm vẫn cho maxdiff **0** trên encoding của chính nhóm đó.
Nguồn: V5.1 cell7, `encode_bayesian_m_estimate`; `outputs/v51_model_analysis_20261212/smoke_preprocessing_evidence.json`,
`encoding_group_diagnostics`. Đây là kiểm helper, không chứng nhận toàn bộ hệ không leakage.

**[Sự thật từ repo]** Merchant-relative của cây gồm risk trừ mean merchant và
amount/(median merchant+1); GLM lấy thêm log1p cho tỉ số amount. Cây có bin frequency từ
19 quantile cutpoints dự kiến, có thể ít hơn khi edges trùng. Nguồn: V3 cells9,11;
V5.1 cells7–8. **[Suy luận]** So amount với ngữ cảnh merchant có thể hợp lý hơn dùng một
ngưỡng chung cho mọi loại cửa hàng; tác dụng nhân quả riêng chưa được xác nhận chỉ từ gain tổng.

<a id="fold"></a>
## Các lớp fold và nhãn nào được phép biết

**[Kiến thức nền]** Fold là một phần của dữ liệu; seed xác định ngẫu nhiên để có thể lặp lại.
Stratification giữ tỷ lệ lớp gần nhau, không bảo đảm độc lập theo người dùng/thời gian.
Không có customer ID hay time split được chứng minh trong luồng này; đừng gọi random CV là
kiểm tra deployment drift.

**[Sự thật từ repo]** Bảng sau phân biệt các nhiệm vụ. Nguồn: V1 cells8,10,12,16;
V3 cells4,9,11,17; V5.1 cells5,7,10–12.

| Lớp | V1 | V3 / V5.1 | Đánh giá đúng phạm vi |
|---|---|---|---|
| Outer CV | 5-fold seed42 | V3 cùng 5-fold seed42 | Base OOF, không tự là OOF policy full refit |
| TE cho train | Cây dùng nhóm inner; GLM TargetEncoder cv5 | Nhóm theo feature/seed; exact cây dùng stratified5 | Tránh tự học nhãn của nhóm đang mã hóa |
| GLM offset | Chưa có trong ba thành viên V1 | V3 inner5 trong outer train; V5.1 inner5 trên full train | Margin train ngoài mẫu cho cây residual |
| Early stopping | V1 cây khóa rounds; XGB bỏ 10% outer train để bagging | Một số nhánh V3 có 10% ES holdout; full V5.1 dùng pilot rồi khóa rounds | Inner ES không phải outer-held |
| Meta | Fixed rank weights; lựa chọn blend nhìn OOF | Học weights trên bank OOF; cùng fold chính | Có phụ thuộc gián tiếp qua base OOF của meta-train |
| Calibration | Không có probability calibration cuối | Logistic một chiều trên score OOF V3 | Metric logloss trên cùng score/y sau fit cal không hoàn toàn ngoài mẫu |

**[Sự thật từ repo]** V1 TargetEncoder không được truyền `random_state` ở ba constructor,
dù outer seed đã khóa. V3 các permutation có seed tường minh; helper dùng int8 arange nên
size nhóm có chút lệch so với int64. Nguồn: V1 cell12; V3 cell6; kiểm helper ở
`outputs/v51_model_analysis_20261212/smoke_preprocessing_evidence.json`. **[Suy luận]** Cần
ghi cả RNG và dependency khi nói “reproducible”; outer seed một mình chưa đủ.

**[Kiến thức nền]** Để đánh giá toàn hệ: giữ outer-held ngoài việc tạo TE, fit models,
chọn vòng, tạo inner OOF và học meta. Ví dụ meta giữ A nhưng feature OOF của B được sinh
bởi model học A+C thì nhãn A vẫn ảnh hưởng gián tiếp đến meta-train. Giới hạn này khác
với việc cố ý đưa target test vào feature.

<a id="replay"></a>
## Tái lập từ artifact khác với train lại

**[Sự thật từ repo]** V1 hàm `is_cache_valid` chỉ kiểm chiều dài. V3 kiểm SHA nếu file có
entry tương ứng trong manifest; V5.1 `archive_file(..., verified=True)` so SHA theo manifest.
Nguồn: V1 cell12; V3 cell7 và cell9; V5.1 cell5. Không suy rộng các kiểm này thành xác minh
toàn bộ provenance hoặc ID/label mapping khi array không kèm ID riêng.

**[Sự thật từ repo]** Source V3 có thể train khi thiếu cache nhưng chỉ xuất CSV ở cuối,
không tự đóng gói lại bank/manifest. Đường raw scratch → V5.1 cần một bước export riêng.
Nguồn: V3 cell21; `reports/V1_V3_V51_Canonical_Flow_20261213.md`, §7. Package/hardware khác
có thể tạo prediction khác; giữ bank gốc là cách nhận diện đúng thử nghiệm lịch sử.

Tiếp tục đọc [mô hình](03_models.md), [từng phiên bản](04_version_by_version.md) hoặc
[các khoảng trống](08_inconsistencies_and_gaps.md).
