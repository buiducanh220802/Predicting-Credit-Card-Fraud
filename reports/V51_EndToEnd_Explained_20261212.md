# V5.1 full refit — giải thích end-to-end từ input đến submission

**Cập nhật 13/12/2026:** đã tìm thấy gói V3 gốc trong Downloads, xác minh 21 artifact
và nguồn Frozen V1. Bản V3 research chính là bản đặt nhãn V2 trong release archive.
Đọc [luồng chuẩn V1 → V3 → V5.1](V1_V3_V51_Canonical_Flow_20261213.md) để có mapping tên,
notebook gốc, manifest và đường chạy không cần V1 predictions. Phần kiểm thử ngày12/12
vẫn là record của lượt đầu, không phải huấn luyện lại sau khi tìm thấy nguồn.

Ngày phân tích: 12/12/2026. Notebook nguồn: [V5_01_Full_Refit.ipynb](../references/V5_01_Full_Refit.ipynb).
CSV được hỏi: `submission_v5_full_refit.csv`, nằm trong `V5.1.zip` và được sao nguyên byte thành
`kaggle_inputs/v51_refit_test.csv`.

Tài liệu này mở rộng [phân tích trước](V51_Model_Analysis_20261212.md). Những con số được chia rõ thành:
code thực thi quy định gì, artifact lịch sử đã lưu gì, và phép kiểm tra nhỏ nào thực sự đã chạy.
Không có huấn luyện hoặc lựa chọn mô hình mới trong lượt phân tích này.

## 1. Mô hình này giải bài toán gì?

Một dòng là một giao dịch. Đầu vào mô tả số tiền, hành vi giao dịch, thẻ, merchant,
thiết bị và các cờ rủi ro. Nhãn `is_fraud` bằng 1 khi giao dịch là gian lận và bằng 0
khi hợp lệ. Mô hình tạo một số trong [0,1] cho từng dòng test.

Metric cuộc thi là ROC-AUC: xác suất một giao dịch gian lận được xếp điểm cao hơn một
giao dịch hợp lệ lấy ngẫu nhiên, có quy tắc xử lý điểm bằng nhau. AUC 0,95123 không
có nghĩa là phát hiện đúng 95,123% gian lận hoặc phân loại đúng 95,123% tổng số dòng.
Notebook xuất điểm liên tục; không học ngưỡng quyết định, không tối ưu riêng precision,
recall hoặc một ngân sách điều tra cố định.

Theo hồ sơ dữ liệu của dự án, train có 699.960 dòng, 11.689 positive, khoảng 1,67%.
Test có 299.984 dòng. Không có nhãn test trong workspace.

V5.1 là một ensemble 10 thành viên kế thừa V3. Tên phiên bản biểu thị lượt phát triển;
không phải một họ thuật toán mới. Các họ thật sự gồm logistic regression có spline/TE,
LightGBM, XGBoost và CatBoost.

## 2. Sơ đồ toàn bộ hệ thống

```mermaid
flowchart TD
    D["train.csv, test.csv, sample_submission.csv"] --> R["24 feature gốc; bỏ id và label khỏi X"]
    R --> K["93 khóa giá trị/chữ số/nhóm, không dùng nhãn"]
    R --> G["Feature GLM: spline, one-hot, TE, frequency"]
    K --> G
    K --> T["69 feature cho cây"]
    R --> T
    Y["Nhãn train"] --> G
    Y --> T
    G --> A3["GLM nền: A3"]
    G --> A4["GLM mở rộng: A4"]
    A3 --> OFF["Margin train cross-fit; margin test từ full train"]
    T --> ST["Cây độc lập: B2, B3, C0, D1"]
    T --> RES["Cây có offset: B6, C2, D2"]
    OFF --> RES
    RES --> B5["B5: dùng lại 3 seed B6"]
    ST --> P["10 vector test full refit sau trung bình seed"]
    RES --> P
    B5 --> P
    A3 --> P
    A4 --> P
    V3["Checkpoint V3: OOF và test cũ của 10 thành viên"] --> META["5 bộ chuẩn hóa và trọng số simplex học từ OOF V3"]
    Y --> META
    META --> M["Áp bộ trộn V3 lên 10 vector test full refit"]
    P --> M
    V3 --> CAL["Logistic calibration học từ score OOF V3"]
    Y --> CAL
    M --> PROB["Xác suất test"]
    CAL --> PROB
    PROB --> CSV["submission_v5_full_refit.csv: id,is_fraud"]
```

Sơ đồ có hai phần học khác nhau: mô hình nền full refit tạo prediction test mới;
OOF V3 cung cấp dữ liệu học bộ trộn và calibration. CSV Grandmaster không tham gia
huấn luyện V5.1. Việc phối GM80/V5.1_20 diễn ra ở notebook khác, sau khi V5.1 đã có CSV.

## 3. Input bắt buộc và bước đọc dữ liệu

Chế độ FULL cần:

1. Ba CSV cuộc thi: `train.csv`, `test.csv`, `sample_submission.csv`.
2. `research_v3.zip` hoặc thư mục chứa `v3_manifest.json` cùng các array được manifest tham chiếu.
   Đây là checkpoint huấn luyện V3 trước đó, có OOF/test từng thành viên và margin GLM.
3. NumPy, pandas, SciPy, scikit-learn, threadpoolctl, LightGBM, XGBoost và CatBoost.

Gói `V5.1.zip` hiện có giữ kết quả refit, nhưng không thay thế đủ input `research_v3.zip`.
Ngày 13/12 đã tìm được `C:/Users/ADMIN/Downloads/research_v3.zip`, đủ raw frozen bank
10 thành viên và manifest V3 gốc. Đã xác minh SHA của toàn bộ 21 artifact; các bản source/metadata
nhỏ được lưu trong `outputs/v3_to_v51_lineage_20261213/sources/`. Lượt này chưa fit lại meta
hoặc replay FULL. Gói V3 mới tìm được đáp ứng contract input của notebook V5.1.

`set_data()` làm các việc sau:

- Tìm duy nhất thư mục có đủ ba CSV và cột `merchant_risk_score`, hoặc dùng `V5_DATA` chỉ định.
- Kiểm tra sample có đúng hai cột `id,is_fraud`, cùng thứ tự ID với test.
- Kiểm tra ID train/test duy nhất và không giao nhau, nhãn train có đủ 0 và 1.
- Lấy tên feature từ các cột test trừ `id`, kiểm tra đúng tập 24 cột mong đợi.
- Trong FULL, yêu cầu ID train chính xác `0..699959`, test chính xác `699960..999943`.
- Ghép phần feature train và test thành một dataframe, không ghép nhãn vào feature.
- Categorical chuyển thành pandas category; danh mục là các giá trị train+test đã sắp xếp.
  Boolean chuyển int8; các biến số còn lại chuyển float32.

Nhãn nằm riêng trong `y_all`, chỉ có chiều dài train. Vị trí test trong dataframe ghép là
`TE_IDX = 699960..999943`. Tên `TE_IDX` ở đây chỉ tập hàng test/apply; không phải một phép
target encoding riêng.

Code không có pipeline imputation tổng quát. Việc cast, lấy log, dựng integer keys và spline
đòi hỏi input phù hợp. Kiểm tra lần này xác nhận mẫu thật trong `smoke_inputs/` không có missing;
không suy rộng phép kiểm đó thành kiểm tra missing toàn bộ train trong lượt này.

## 4. Đầy đủ 24 feature gốc

| Nhóm | Feature |
| --- | --- |
| 6 continuous | `amount_usd`, `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd`, `velocity_score`, `merchant_risk_score` |
| 7 count/time | `cvv_retry_count`, `txn_count_last_24h`, `customer_age`, `card_age_months`, `prior_disputes`, `day_of_week`, `time_of_day_hour` |
| 5 categorical | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| 6 boolean | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` |

`id` chỉ giữ vai trò khóa và thứ tự xuất. `is_fraud` là target. Trong các fit GLM/cây,
code không đặt class weight hoặc scale_pos_weight riêng. Nó dùng nhãn với tần suất tự nhiên,
regularization và xác suất/logit; stratification giúp phân phối positive giữa các fold gần nhau.

## 5. Các lớp fold — cần hiểu đúng từng lớp

| Lớp | Cấu hình FULL | Học hoặc kiểm tra việc gì? |
| --- | --- | --- |
| Outer folds V3 | 5-fold stratified, shuffle, seed 42 | Tạo bank OOF V3; mỗi fold có 559.968 train / 139.992 held-out |
| Nhóm TE exact cho cây | 5-fold stratified trong `fit_rows`, seed=`seed + fold` | Tránh dùng nhãn nhóm chứa dòng train khi tạo exact TE |
| Nhóm TE GLM và int/dec/lead cho cây | 5 nhóm ngẫu nhiên, seed thay theo feature/seed/fold | Cross-fit các bảng thống kê nhãn; không train 5 cây vì có 5 nhóm này |
| Inner GLM offset của full refit | 5-fold stratified, split seed 115 | Tạo margin ngoài mẫu cho từng dòng train |
| Seed GLM bên trong mỗi offset fold | 42 và 2026 | Trung bình hai lần xây feature/fit GLM cho held-out margin |
| Pilot chọn số vòng | 5 folds V3 khi refit toàn train | Chọn best iteration của C0/B6/C2/D1/D2 |
| Meta folds | Cùng 5-fold seed 42 trên bank OOF V3 | Học chuẩn hóa và simplex weights trên phần meta train |
| Early stopping khi tái dựng baseline qua `base_fold()` | Một phần 10% của outer train | Chọn vòng cho các nhánh có early stopping; khác pilot full refit |

`15` truyền vào `full_refit`/`margin` là tag để tạo seed và cache, không có nghĩa là 15-fold.
Trong full offset, `100 + fold = 115` là seed chia 5 inner folds.

Full refit không tạo OOF mới cho 10 thành viên full models: mô hình fit toàn train không có
nhóm train nào được giữ ngoài. OOF V3 là một artifact khác và được giữ nguyên.

## 6. Key bank: biến một con số thành nhiều cách nhìn

`build_key_bank()` chỉ đọc feature, không đọc target. Một khóa là một nhóm giá trị có thể
dùng để đếm hoặc tính rủi ro. Nó chưa phải feature target encoding cuối cùng.

Trên 4.096 train và 512 test thật, đã chạy riêng helper này và xác nhận 93 khóa:

- 24 khóa `exact` cho toàn bộ feature.
- 42 khóa trên 6 continuous: int, dec, last_dig, first_dec, cent_rem, tens, tenths.
- 18 khóa lead1, lead2, int_div10 trên 6 continuous, khi giá trị nguyên lớn nhất đủ điều kiện.
- Hai khóa nhóm tuổi `customer_age // 10` và `card_age_months // 10`.
- Bảy khóa tổ hợp boolean/category.

Ví dụ giải nghĩa toán học cho `amount_usd = 123.45`, với độ chính xác d=2:

| Khóa | Giá trị trước factorization |
| --- | --- |
| exact | 123,45 sau round hai chữ số thập phân |
| int | chuỗi `123` |
| dec | chuỗi `45` |
| cents | 12.345, biến trung gian, không phải cột raw mới |
| last_dig | 5 |
| first_dec | 4 |
| cent_rem | 45 |
| tens | `12345 // 1000 = 12` |
| tenths | `12345 // 10 = 1234` |
| lead1 | `3 × 10 + 1 = 31` |
| lead2 | `3 × 100 + 12 = 312` |
| int_div10 | `123 // 10 = 12` |

Lead1/lead2 chứa cả số chữ số phần nguyên, giúp phân biệt mức độ lớn thay vì chỉ giữ chữ số đầu.
Sau factorization, mã nhóm có thể thành 0,1,2...; đó chỉ là ID nhóm, không còn là số tiền.
Các code này chủ yếu được dùng để tra TE; không nên diễn giải độ lớn của code như rủi ro.

Chi tiết triển khai cần giữ khi tái lập:

- `int/dec` lấy từ chuỗi sau round, không pad phần lẻ thành đúng hai ký tự. Ví dụ 12,10 có thể
  thành chuỗi `12.1`, dec=`1`. Còn `cent_rem` là lượng tử số học và cho 10.
- Velocity/risk score có d=1; vì vậy `last_dig`, `first_dec` và `cent_rem` có thể biểu diễn cùng
  một chữ số. Tên `tenths` cũng có ý nghĩa khác giữa d=1 và d=2; phải đọc công thức integer.
- `lead*` chỉ được tạo nếu phần nguyên max >=20. Dữ liệu smoke thật thỏa điều kiện cho cả sáu
  continuous; không mặc định 93 khóa với mọi dataset bất kỳ.

Bảy khóa tổ hợp gồm: bitmask sáu cờ, CVV×auth, merchant×auth, merchant×new_merchant,
IP mismatch×foreign, channel×VPN, channel×billing mismatch.

## 7. Target encoding hoạt động chính xác thế nào?

Giả sử một key k có n_k dòng và s_k positive trong phần được phép fit; tỷ lệ positive chung
là pi. Encoder tính:

`p_k = (s_k + alpha * pi) / (n_k + alpha)`

`TE_k = log(p_k / (1 - p_k))`.

Probability được clip vào `[1e-6, 1-1e-6]` trước khi lấy logit.
Alpha đóng vai trò sức nặng prior: n nhỏ thì kéo về tỷ lệ toàn tập mạnh; n lớn thì dữ liệu
của nhóm ảnh hưởng nhiều hơn. Khi key chưa từng xuất hiện trong fit, n=s=0, kết quả quay về pi.
Không có một cổng min_freq loại bỏ key hiếm riêng trong helper này; smoothing xử lý mức độ tin
cậy của nhóm nhỏ. Hành vi của key có đúng một vài quan sát vì vậy cần phân biệt với encoder
cắt hẳn nhóm hiếm.

Đối với apply/test, bảng được học từ toàn bộ `fit_rows`. Đối với một dòng train nằm trong
nhóm inner h, encoder trừ count/positive của cả nhóm h, đồng thời tính lại prior từ các nhóm
còn lại. Vì vậy nhãn của dòng và những dòng cùng inner group không đi vào encoding của nhóm đó.

Đã kiểm tra helper gốc trên dữ liệu smoke thật: đổi toàn bộ nhãn trong một inner group rồi
tính lại bằng cùng grouping; encoding của chính group bị giữ ngoài không đổi, max error=0.
Đây là phép kiểm kỹ thuật của encoder; không phải đánh giá mô hình hoặc chứng nhận toàn bộ
stack không có mọi đường phụ thuộc nhãn.

Ví dụ thật từ smoke: test ID 699960 có amount 28,21. Trong 4.096 dòng train mẫu có 2 dòng
cùng exact amount, 0 positive; prior=68/4096=0,0166015625. Với alpha=50 của GLM:

`p = (0 + 50 * 0.0166015625) / (2 + 50) = 0.0159630408654`

`TE_exact_amount = -4.12138735`, float32 helper cho `-4.12138748`.

Test ID 699961 có amount 644,90, key này chưa xuất hiện trong fit mẫu; encoder trả về logit
prior khoảng -4,08151755. Các thống kê này chỉ minh họa smoke; full train sẽ cho bảng TE khác.

Một chi tiết nhỏ đã xác nhận: `get_dot_inner_permutation()` tạo `arange` bằng int8 rồi `%5`.
int8 quay vòng sau 127 nên group không cân bằng hoàn toàn như arange int64. Với 4.096 dòng,
size thật là `[816,816,832,816,816]`, thay vì `[820,819,819,819,819]` theo int64. Encoder vẫn
loại đúng nhóm; hiện chưa có bằng chứng chi tiết này làm AUC thay đổi. Không sửa notebook gốc.

## 8. GLM A3 và A4 nhìn dữ liệu thế nào?

Mô hình được gọi A3 trong bank, nhưng hàm fit dùng variant `A1`, C=1. A4 dùng variant `A4`,
C=0,5. Tên A3 là tên thành viên kế thừa, không phải một class riêng trong thư viện.

Sau feature engineering, logistic regression vẫn có dạng:

`z(x) = intercept + beta_1 * phi_1(x) + ... + beta_p * phi_p(x)`

`p(x) = sigmoid(z(x))`.

Nó tuyến tính theo các feature phi, trong khi phi chứa spline, log, TE và tương tác nên có thể
biểu diễn quan hệ phi tuyến với giá trị gốc.

| Khối | Thành phần | Số cột |
| --- | --- | ---: |
| Linear | velocity, merchant risk, distance, cùng 7 biến count/time; StandardScaler | 10 |
| Log | log1p(amount), log1p(balance), log1p(hours), sau đó scale | 3 |
| Boolean | 6 cờ, số cờ/6, >=2 cờ, >=3 cờ, POS/ATM×VPN, POS/ATM×billing, IP×foreign | 12 |
| Categorical OHE | 5 cột category và CVV×auth, drop first, unknown ignore | Thay theo category thấy trong fit; smoke suy ra 43 |
| Uniform spline | merchant risk và velocity; 10 knots, degree 3, include_bias=False | 22 |
| Quantile spline | age, card age, log1p(hours/amount/balance/distance); 7 knots, degree 3, include_bias=False | 48 |
| TE/relative/frequency A3 | 24 exact TE +30 multi-resolution TE +2 group relative +14 frequency/count | 70 |
| TE/relative/frequency A4 | Khối A3 cộng 30 digit keys, 2 age buckets, 7 interaction keys | 109 |

Hai nhóm spline dùng extrapolation linear và được scale riêng sau transform. Công thức số
basis, với include_bias=False ở cấu hình này, là `n_knots + degree - 2` cho mỗi biến;
đã đối chiếu [tài liệu SplineTransformer 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.SplineTransformer.html).

Trong smoke, các category của OHE có cardinality 12/5/5/5/8/14, tổng sau drop first là 43.
Vì thế số chiều GLM suy ra từ code và category smoke là 208 cho A3, 247 cho A4.
Các khối TE 70/109 đã chạy thật; OHE/spline/scaler không được thực thi trong lượt này do
runtime hiện tại thiếu SciPy/sklearn. Số chiều full phụ thuộc category quan sát ở mỗi fit.

Chi tiết TE của GLM:

- Exact continuous alpha=50, exact category/count/boolean alpha=30.
- Int, dec, cent_rem, tens, tenths của 6 continuous: alpha=50.
- A4 thêm last_dig, first_dec, lead1, lead2, int_div10: alpha=50.
- A4 thêm age bucket: alpha=50; bảy interaction keys: alpha=30.
- Merchant risk trừ mean theo merchant; log1p của amount/median merchant.
- Mỗi continuous thêm frequency và log1p(count); merchant/auth thêm frequency.

Scaler, spline knots, OHE categories và thống kê theo nhóm được fit trên `fit_rows` của
GLM tương ứng. Trong train, khối frequency không trừ chính dòng đang đếm; nó không dùng
target nhưng cách đếm train/test có khác biệt với key rất hiếm.

LogisticRegression dùng lbfgs, tối đa 600 iterations trong FULL, tol=1e-4. C nhỏ hơn ở A4
tạo regularization mạnh hơn trong cách biểu diễn đó. `max_iter=600` là số bước solver,
không tương đương 600 cây boosting. Code lấy `decision_function`, tức raw logit.

## 9. Các cây nhận 69 feature nào?

| Khối | Số cột | Mục đích |
| --- | ---: | --- |
| Raw | 24 | Giữ đầy đủ giá trị gốc và native categories |
| Int/dec TE trên 6 continuous | 12 | Học rủi ro phần nguyên/phần lẻ; alpha=100 |
| Exact TE trên mọi raw feature | 24 | Học rủi ro theo giá trị chính xác; alpha=20 |
| Merchant-relative | 2 | Risk trừ mean theo merchant; amount/(median merchant+1) |
| Bin frequency | 3 | Tần suất của bin khoảng 20 phân vị: amount/balance/distance |
| Lead2 TE | 4 | Phần đầu giá trị của amount/balance/hours/distance; alpha=50 |
| Tổng | 69 | 24 raw +45 engineered |

Quantile edges và frequency fit trên `fit_rows`. Nếu trùng nhiều quantile, số bin có thể
ít hơn 20. Group mean/median cũng chỉ lấy từ fit rows, có fallback global nếu nhóm không có fit.
Khối amount-relative của cây không có log1p, khác khối tương ứng trong GLM.

Các category gốc vẫn được giữ: LightGBM nhận pandas category, XGBoost bật enable_categorical,
CatBoost nhận tên cat_features và giá trị string. Vì thế cây đồng thời thấy numeric raw,
category gốc và các số thống kê rủi ro; không phải toàn bộ category đã bị thay bằng TE.

Về khả năng học: TE có thể gom quan hệ khó chia ngưỡng thành một trục rủi ro thuận tiện,
cây nông dùng các trục đó để học tương tác. Alpha và giới hạn lá giúp hạn chế phản ứng mạnh
với nhóm hiếm. Hiệu quả thực tế cần validation; tên `zero-leakage` trong docstring tự nó
không chứng minh mọi tầng pipeline đều được đánh giá độc lập.

## 10. GLM offset: vì sao cây học ít vẫn có thể hữu ích?

Với GLM margin m(x), nhánh offset tối ưu prediction có dạng:

`p(x) = sigmoid(m(x) + F_tree(x))`.

GLM đã giải thích phần quan hệ cộng/trơn. Cây học điều chỉnh logit cho những vùng mà cách
giải thích ấy còn thiếu. Vẫn fit nhãn nhị phân bằng loss phân loại; không chuyển mặc định
thành bài toán hồi quy trực tiếp `y-p`.

Ví dụ minh họa độc lập với output thật: GLM cho p=0,02, logit khoảng -3,892. Nếu cây cộng
0,7 vào margin, probability mới khoảng 0,0394. Cộng 0,7 logit tương đương nhân odds với exp(0,7),
không tương đương cộng 0,7 vào xác suất.

Trong full refit, `margin(all_rows, TE_IDX, 15)`:

1. Chia toàn train thành 5 inner folds, split seed 115.
2. Với mỗi inner held-out, fit hai GLM A1 trên 4/5 còn lại, dùng seed 42 và 2026 trong
   công thức tạo seed feature; trung bình hai raw prediction vào đúng hàng held-out.
3. Ghép thành `off['train']` dài 699.960: mỗi dòng chưa được GLM sinh margin học nhãn của chính dòng đó.
4. Fit năm GLM A1 trên toàn train, ứng với năm seed chính; trung bình prediction test
   thành `off['apply']` dài 299.984. Vector này cũng chính là thành viên test A3.

Offset train từ GLM fit 80% dữ liệu và offset test từ GLM fit 100% không có cùng nguồn
huấn luyện. Cross-fitting giải quyết phụ thuộc nhãn trực tiếp; nó không xóa mọi khác biệt
phân phối giữa hai vector đó.

Lịch sử V4.4 đã thử thay nền A3 bằng A4 cho C2. Trong `V4.4.zip`,
`full/V4.4/component_summary.json` ghi C2 control 0,95087646, candidate 0,95084621;
`V4.4_screen.json` ghi ensemble từ 0,95107708 xuống 0,95105158, thắng 1/5 folds.
Đây là phép thử trên hệ V3, không phải phép đo full refit V5.1, nhưng cho thấy một GLM
giàu feature hơn không tự động tạo nền tốt hơn cho cây phần dư. A4 có thể hữu ích như một
thành viên độc lập trong khi A3 tiếp tục giữ vai trò offset.

Ba thư viện xử lý cộng offset khác nhau trong code:

- LightGBM: đưa `init_score` lúc fit; khi predict raw score, code cộng thêm `ma` thủ công.
- XGBoost: truyền `base_margin` trong DMatrix cho cả train/apply, lấy `output_margin=True`.
- CatBoost: truyền `baseline` trong Pool cả train/apply, lấy RawFormulaVal. Khi Pool có baseline,
  prediction đã bao gồm baseline, phù hợp với [ví dụ chính thức của CatBoost](https://catboost.ai/docs/en/concepts/python-usages-examples).

Nếu tự thêm ma lần nữa cho CatBoost hoặc bỏ ma ở LightGBM, ý nghĩa prediction thay đổi.
Tài liệu này mô tả code gốc; không chạy lại các thư viện cây để đo behavior tại runtime hiện tại.

## 11. Đầy đủ cấu hình mô hình cây

### LightGBM

Các nhánh B2/B3/B6 dùng objective binary, metric auc, depth=2, subsample=0,8,
subsample_freq=1, giới hạn CPU threads <=4.

| Tham số | B2 | B3 | B6 |
| --- | ---: | ---: | ---: |
| Leaves | 3 | 4 | 4 |
| Learning rate | 0,03 | 0,03 | 0,025 |
| Feature fraction | 0,70 | 0,75 | 0,55 |
| Min child samples | 80 | 60 | 100 |
| Lambda L2 | 2 | 1 | 5 |
| Full rounds | 2800 | 2200 | 376 |
| GLM offset | Không | Không | Có |

B5 lấy prediction B6 từ ba seed 7/42/2026; không gọi thêm một loại estimator B5.
LightGBM không được cấu hình device GPU trong hàm này, kể cả USE_GPU=True.

### XGBoost

C0/C2 dùng binary:logistic, eval_metric auc, histogram, lossguide, max_depth=0,
subsample=0,8, lambda=3, max_bin=256, max_cat_to_onehot=8, enable_categorical=True,
CPU threads <=4. Giới hạn leaves quyết định độ phức tạp dù max_depth=0.

| Tham số | C0 standalone | C2 offset |
| --- | ---: | ---: |
| Max leaves | 3 | 5 |
| Learning rate | 0,03 | 0,025 |
| Feature fraction | 0,65 | 0,50 |
| Min child weight | 15 | 10 |
| Full rounds | 2543 | 844 |

Device là cuda nếu V5_GPU=1, ngược lại cpu. Raw prediction là margin.

### CatBoost

D1/D2 đều depth=3, one_hot_max_size=16, eval_metric=AUC, CPU threads <=4,
allow_writing_files=False. Loss_function không được truyền tường minh trong source;
với target có đúng hai giá trị, default được tài liệu mô tả là Logloss, xem
[CatBoostClassifier](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier).
Trong pipeline này, AUC là metric chọn vòng; objective tối ưu vẫn là loss phân loại.

| Tham số | D1 standalone | D2 offset |
| --- | ---: | ---: |
| Learning rate | 0,03 | 0,025 |
| L2 leaf reg | 10 | 15 |
| Random strength | 1,5 | Để default |
| Full iterations | 3611 | 1178 |
| Seed count | 3 | 5 |

Task type CPU/GPU theo V5_GPU. Số cây nông nhiều không tự biến thành một cây sâu duy nhất:
các vòng boosting cộng dần nhiều điều chỉnh, còn mỗi cây có độ phức tạp thấp.

Ngưỡng one_hot_max_size=16 cũng có ý nghĩa: category có tối đa 16 mức được CatBoost xử lý
one-hot và không tính Ctr cho những feature ấy, theo
[tài liệu tham số](https://catboost.ai/docs/en/references/training-parameters/common).
Năm raw category trong smoke có 12/5/5/5/8 mức, đều dưới ngưỡng. Vì vậy không nên mặc định
rằng mọi lợi ích CatBoost ở đây đến từ ordered target statistics nội bộ; nó còn có bộ cây,
cách regularize và các TE numeric do notebook tạo trước.

## 12. Seed averaging và sự phụ thuộc giữa 10 thành viên

Seed chính là 7/42/101/777/2026. Ở full_refit, tree random seed truyền vào thư viện là
`s+15`, tức 22/57/116/792/2041. Feature TE cũng thay seed theo s và fold tag.
Do đó multi-seed tạo cả nhiễu phân nhóm encoding và ngẫu nhiên của cây; không chỉ đổi khởi tạo.

Thứ tự tính trung bình quan trọng:

- B2/B3 trả probability từng seed. Code trung bình probability trước, sau đó clip và logit
  lúc dựng ma trận meta. `logit(mean(p_seed))` thường khác `mean(logit(p_seed))`.
- A3/A4/B5/B6/C0/C2/D1/D2 ở thang raw margin; code trung bình margin.
- B6 là mean 5 seed, B5 là mean 3 seed của chính B6. Khi meta giữ cả hai, nó có thể tăng
  ảnh hưởng bộ ba seed mà không train thêm cây. Đây là một dạng linh hoạt trong trọng số
  seed; không phải nguồn mô hình độc lập.
- A3 vừa có một cột riêng vừa có mặt trong các nhánh offset. Trọng số trực tiếp thấp của
  A3 không chứng minh rằng loại GLM nền sẽ ít ảnh hưởng.

Các dự đoán test đã lưu cho tương quan Spearman với A3 khoảng: A4 0,998962; B6 0,998881;
C2 0,997412; D2 0,999230. D1 khoảng 0,980635. Đây là mô tả tương quan test, không xác định
đóng góp AUC của từng nhánh. Muốn đo đóng góp cần ablation trên validation phù hợp.

## 13. Pilot chọn số vòng và dữ liệu full refit

Trong `round_pilots(all_rows,15,...)`, vì đang FULL/split42/toàn train, code dùng lại FOLDS V3.
Mỗi pilot fit cây trên 559.968 dòng, early stop trên 139.992 dòng. Feature encoding của pilot
được dựng từ phần fit; margin lấy từ checkpoint clean GLM tương ứng, được kiểm SHA khi đọc.
Pilot không dùng nhãn test. Các margin checkpoint gốc là một phần của input tin cậy cần giữ.

Pilot dùng một seed cấu hình 42 cộng tag cho mỗi fold; không chạy cả năm seed cho mỗi pilot.
Patience là 150; caps C0=4500, B6=3000, C2=3500, D1=4000, D2=3000.

| Pilot | C0 | B6 | C2 | D1 | D2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 2750 | 356 | 767 | 3977 | 1553 |
| 1 | 2173 | 270 | 74 | 3283 | 63 |
| 2 | 2312 | 342 | 191 | 3999 | 31 |
| 3 | 2159 | 958 | 1284 | 3188 | 1154 |
| 4 | 2515 | 242 | 900 | 3036 | 1071 |
| Median | 2312 | 342 | 767 | 3283 | 1071 |
| Round(1,10 × median) | 2543 | 376 | 844 | 3611 | 1178 |

Ví dụ C2: 767×1,10=843,7, làm tròn 844. Median giúp hạn chế một pilot dừng rất sớm hoặc muộn;
hệ số 1,10 là giả thuyết cố định trong recipe, không có bằng chứng ở đây rằng nó là hệ số tối ưu.
C2/D2 có best iteration chênh mạnh giữa các fold; cần giữ điều này khi diễn giải độ ổn định.

B2/B3 giữ số vòng gốc 2800/2200, không qua pilot. B5 dùng số vòng B6.
Sau khi khóa rounds, các fit cuối đều dùng toàn bộ 699.960 dòng, không cắt riêng early-stopping
holdout lần nữa. Với những nhánh V3 trước đó fit trên 90% của outer train, lượng dữ liệu
tăng từ khoảng 72% toàn train lên 100%; với nhánh fit đủ outer train, từ 80% lên 100%.

Đường `base_fold()` tái dựng V3 còn chọn vòng C0 bằng một pilot 10% holdout, nhân 1,08 rồi
clip vào [600,4400] trước khi refit outer train. Full V5.1 thay bước này bằng median năm pilot
nhân 1,10 nói trên. Vì thế thay đổi không chỉ là số dòng; chính sách số vòng cũng đổi ở C0
và các nhánh có early stopping.

## 14. Thứ tự chạy thật của full_refit()

```python
bank, base = load_base()               # OOF/test V3 và bộ trộn đối chứng
rounds = round(1.10 * median(pilots))   # 5 pilot cho 5 loại cây
off = margin(all_train, test_rows, 15)  # train crossfit margin + test full margin
pred['A3'] = off['apply']
for seed in five_seeds:
    X = tree_features_from_all_train(seed)
    predict_A4_and_trees_on_test(X, off, rounds)
    reuse_B6_for_B5_if_seed_in_three_seed_subset()
changed = {m: (bank[m].oof, mean(new_test_predictions[m])) for m in members}
_, test_score, _ = blend(changed)       # meta train vẫn là OOF V3
prob = calibrated(base.oof_score, test_score)
write_submission(prob)
```

Đây là pseudocode giải thích luồng, không phải notebook mới để chạy.

Nếu cache refit đều chưa có nhưng checkpoint V3 đã có, source hàm cho số fit nền lý thuyết:

| Công việc | Số fit |
| --- | ---: |
| 5 pilot ×5 loại cây | 25 |
| 5 inner offset folds ×2 GLM | 10 |
| GLM nền fit full train cho test, 5 seed | 5 |
| A4 fit full train, 5 seed | 5 |
| 6 loại cây ×5 seed +D1×3 seed | 33 |
| Tổng base-estimator fits mới | 78 |

Số này không bao gồm công huấn luyện V3 trước đó, các lần tối ưu simplex và logistic calibration.
Cache có sẵn có thể bỏ qua nhiều fit. Không có runtime huấn luyện đầy đủ được đo trong lượt này.

## 15. Ensemble học trọng số như thế nào?

V3 bank có 10 cột OOF, mỗi cột 699.960 dòng. Cùng mỗi thành viên còn có một vector test.
`matrix()` chuyển B2/B3 từ probability sang logit với clip1e-6; các thành viên khác đã là margin.

Với meta fold f, lấy OOF của phần meta train để tính mean mu_fj và std sd_fj cho từng cột.
Std được chặn dưới 1e-6. Sau đó:

`Z_scaled_ij = (Z_ij - mu_fj) / sd_fj`.

Optimizer chọn w, a, b bằng:

`u_i = sum_j w_j * Z_scaled_ij`

`q_i = sigmoid(a * u_i + b)`

`loss = mean(binary_cross_entropy(y_i, q_i)) + 1e-4 * sum_j w_j^2`.

Ràng buộc: mỗi w_j trong [0,1], sum(w)=1, a trong [0,1;10], b trong [-10;0].
SLSQP chạy tối đa 200 bước, ftol=1e-8, có gradient viết tường minh. Nếu không hội tụ hoặc
tham số không hữu hạn, code báo lỗi thay vì xuất một vector tùy ý.

Miền simplex của w là lồi. Tuy nhiên source tối ưu đồng thời a và w qua tích a*w; không có
cơ sở gọi toàn bộ bài toán tham số này là strictly convex hoặc đảm bảo nghiệm toàn cục chỉ
từ chữ Convex trong docstring. Loss chính là BCE, không phải trực tiếp ROC-AUC.

L2 nhỏ trên w và ràng buộc tổng1 khuyến khích không tập trung quá mức; với nhiều cột tương quan,
các nghiệm gần nhau vẫn có thể phân bổ trọng số khác nhau.

Hàm trả về w, còn a/b của lần tối ưu không được dùng trực tiếp khi `blend()` tính output.
Score xuất ra là standardized weighted sum:

`s_f(x) = sum_j w_fj * (z_j(x) - mu_fj) / sd_fj`.

OOF của meta dùng s_f cho held-out của fold f. Test dùng trung bình năm score:

`s_test(x) = (s_0(x) + ... + s_4(x)) / 5`.

V5.1 gọi lại đúng quy trình với OOF cũ và test mới. Vì OOF không đổi, quy tắc học trọng số,
chuẩn hóa và calibration kế thừa cùng nền V3. Thực thi source tính lại các hệ số từ bank,
thay vì đọc nguyên một file meta_model đã serialize.

Điểm then chốt của `changed` là giữ `bank[m][0]`, tức OOF V3. Nó không đưa prediction của
full model trên chính train vào làm OOF. Như vậy không xảy ra việc tự gọi in-sample full-refit
prediction là OOF mới, nhưng cũng chưa có đánh giá trực tiếp chính sách full refit.

## 16. Trọng số nào biết được, trọng số nào còn thiếu?

V5.1.zip không giữ w/mu/sd và calibration coefficients. Trong run V6 có bảng `weights.csv`
cho baseline V3. Ngày 13/12, `v3_manifest.json` gốc xác nhận các mean weights bên dưới;
`final_ensemble_summary.json` gốc còn ghi calibration V3 coef=2,2387013215821976,
intercept=-6,475622240279092. Đây là thông số V3 lịch sử, chưa được dùng để chứng nhận
từng hệ số meta cuối của CSV V5.1; per-fold mu/sd/w cần được xác định đúng khi replay.

| Thành viên | Mean weight baseline V3 trong V6 |
| --- | ---: |
| A3 | 3,9454% |
| A4 | 8,7831% |
| B2 | 12,7580% |
| B3 | 17,0782% |
| B5 | 9,0730% |
| B6 | 10,2194% |
| C0 | 5,1790% |
| C2 | 11,3957% |
| D1 | 13,2728% |
| D2 | 8,2954% |

Đây là mean của năm bộ weights sau chuẩn hóa, không phải feature importance. Đặc biệt:
không lấy phần trăm này nhân trực tiếp probability các thành viên rồi cho rằng tái tạo CSV.
Cần đúng thang từng thành viên, từng mu/sd, w từng fold và calibration cuối.

## 17. Calibration và xác suất cuối

`calibrated(z,t)` fit LogisticRegression C=10, max_iter=1000 với một feature là score OOF V3 z,
target là nhãn train. Prediction của score test t có dạng:

`p_final(x) = sigmoid(gamma * s_test(x) + delta)`.

Code kiểm gamma>0. Vì vậy calibration là phép biến đổi tăng đơn điệu: với cùng một vector
score, thứ tự và ROC-AUC được giữ về toán học. Nó có mục đích đưa score ensemble về thang
xác suất, không tự tạo gain ROC-AUC cho vector ấy.

Calibration fit trên toàn bộ các score OOF V3 và nhãn rồi áp sang test là một bước training
hợp lệ cho prediction test. Tuy nhiên nếu dùng lại những dòng đó để chấm logloss sau calibration,
calibration đã thấy nhãn đánh giá; muốn có metric calibration ngoài mẫu cần cross-fit bước này.

Calibrator cùng các mu/sd/weights học từ chế độ V3 được chuyển sang score full refit. Dù recipe
được giữ, full models và encoding dùng nhiều dữ liệu hơn nên có thể làm phân phối score thay đổi.
Mean probability V5.1 đã lưu khoảng 0,01666263, gần prior train theo hồ sơ; sự gần này không
chứng minh calibration tốt ở mọi phân khúc hoặc xác nhận AUC test.

## 18. Một dòng test thật đi đến CSV ra sao?

ID 699960 có amount=28,21; hours=4,52; distance=17,87; merchant=Fuel; channel=Online;
auth=OTP; device=iPhone; cả sáu cờ boolean bằng false.

Luồng khái niệm: lấy raw values → tra các khóa → tạo encoding theo train hợp lệ → dựng feature
GLM/cây → lấy prediction từng seed → trung bình seed → chuẩn hóa và phối năm meta models → sigmoid
qua calibration → gắn lại ID.

Các margin dưới đây lấy từ chính checkpoint FULL đã lưu, sau trung bình seed và chuyển đúng
thang, không suy từ các feature smoke minh họa ở mục7:

| Thành viên | Score ID 699960 |
| --- | ---: |
| A3 | -8,71644402 |
| A4 | -8,82045686 |
| B2 | -8,37915687 |
| B3 | -8,34736892 |
| B5 | -8,65304975 |
| B6 | -8,65893101 |
| C0 | -8,30995102 |
| C2 | -8,68334770 |
| D1 | -8,64534179 |
| D2 | -8,70644889 |

CSV V5.1 lưu `is_fraud=0.0001787495581685`, khoảng 0,017875%.
CSV V3 cũ cho 0,0001756642123653; GM cho 0,0001585391825353 ở cùng ID.
Đây là prediction của các hệ; nhãn thật dòng test không được biết.

Không thể giải thích đóng góp từng feature từ mười con số margin này. Cần hệ số GLM, model
objects và một phương pháp attribution phù hợp; ZIP hiện tại không giữ các model objects đó.

## 19. Output và checkpoint chứa gì?

Thư mục FULL là `/kaggle/working/s6e11_v5/full/refit/`:

- `submission_v5_full_refit.csv`: ứng viên full refit cần nhận diện.
- `submission_v3_fold_average.csv`: đối chứng V3; nếu input có submission gốc thì copy byte
  nguyên trạng, nếu thiếu thì tính từ bank cũ và calibration.
- `rounds_5fold.csv`: số vòng tốt nhất từng pilot.
- `rounds_full.json`: số vòng khóa để refit full.
- `refit.json`: kích thước train, seed, rounds, smoke flag và tương quan test với V3.

`V5.1.zip` có 17 members: sáu cache margin, năm cache prediction theo seed, một cache pilot,
ba metadata/round files và hai CSV. Cache NPZ lưu prediction array, không phải cây/GLM đã fit.
Không tìm thấy model serialization `.pkl/.joblib/.cbm/.ubj/.model` trong ZIP.

Cache key dùng BUILD, SHA của ba CSV, split, smoke flag, danh sách seed, GPU flag, package
versions và hash train IDs. Mỗi tác vụ còn có token riêng. Cache giúp chạy tiếp và tránh fit lại,
nhưng cần cập nhật BUILD nếu sửa logic mà không làm thay đổi các thành phần khóa còn lại.
Thông tin package được dùng trong fingerprint, nhưng `refit.json` không lưu đầy đủ package versions
hay accelerator. Không suy ra GPU thực tế đã dùng chỉ từ tên notebook hoặc fingerprint cache.

Config mặc định USE_GPU=False. Muốn bật GPU theo source phải đặt V5_GPU=1; flag tác động đến
XGBoost/CatBoost, LightGBM vẫn CPU. Chọn accelerator trên giao diện không tự làm biến Python
này đổi giá trị. CPU threads của estimator và BLAS bị chặn tối đa 4.

## 20. Phạm vi xác nhận leakage và validation

| Hạng mục | Đọc được hoặc kiểm được gì? | Giới hạn |
| --- | --- | --- |
| ID/target làm feature | Không nằm trong raw X | Đã kiểm source và smoke dataframe |
| Key bank train+test | Chỉ dùng X, không dùng y | Là xử lý transductive không nhãn |
| Encoder một dòng train | Bỏ cả inner group khỏi count/positive/prior | Helper đã chạy và label-flip check đúng; không chứng minh toàn stack |
| Offset full train | GLM sinh margin cho dòng được giữ ngoài | Có source và cache shape; không train lại GLM trong lượt này |
| Pilot X | Fit bảng encoding trên pilot fit rows | Margin official vẫn phụ thuộc provenance của input V3 |
| Full models dùng tất cả train labels | Hợp lệ khi dự đoán test mới | Không thể gọi prediction train full là OOF |
| Meta trên bank OOF cố định | Held-out không trực tiếp đi vào fit w của fold đó | Có đường phụ thuộc nhãn gián tiếp qua các OOF khác |
| Calibration | Fit score OOF V3 và y rồi áp test | Chấm calibration trên cùng y không là logloss ngoài mẫu |

Ví dụ đường phụ thuộc meta: với ba folds A/B/C, OOF của B được sinh bởi base model học A+C.
Khi giữ A ngoài meta nhưng dùng OOF của B để fit meta, feature meta-train này đã phụ thuộc
nhãn A qua base model. Vì thế việc chia lại bank OOF không tương đương validation toàn pipeline
giữ A ngoài mọi training. Không có số liệu ở đây định lượng độ lạc quan từ cơ chế này.

Muốn đánh giá toàn kiến trúc nghiêm ngặt, mỗi outer-held phải được giữ ngoài việc dựng TE,
fit GLM/cây, chọn vòng, tạo inner OOF và học meta bên trong outer train. Kết quả legacy vẫn
có giá trị đối chiếu cùng quy trình; nó không tự cung cấp bằng chứng outer-nested toàn hệ.

Một điểm riêng của đường tái dựng V3 `base_fold()`: source dựng X trên toàn outer train trước
khi cắt 10% inner early-stopping holdout. Vì X có TE, feature của các dòng fit có thể đã dùng
nhãn inner holdout. Đây là giới hạn của phép chọn vòng nội bộ ở đường tái dựng; outer validation
vẫn được giữ ngoài outer-train encoding. FULL mặc định đọc frozen V3 bank, không thực thi
`base_fold()`. Ngày13/12 đã tìm được notebook V3 gốc và sao nguyên byte vào
`outputs/v3_to_v51_lineage_20261213/sources/`; việc truy nguồn này không định lượng ảnh hưởng
của lựa chọn vòng hoặc thay thế một lần validation toàn pipeline mới.

## 21. Kết quả thực nghiệm đang biết

| Kết quả | Giá trị | Cách đọc |
| --- | ---: | --- |
| OOF V3 | 0,95107708 | Đối chứng legacy; code kiểm sai số so mốc trong load_base |
| Public V3 | 0,95092 | Bài nộp fold average đã ghi trong lịch sử |
| Public V5.1 | 0,95123 | Khớp ảnh; tăng 0,00031 public so với V3 |
| Số 0,94843 trong ảnh | Chưa có tiêu đề cột | Nếu là private, gap public-private=0,00280 |
| Public GM A | 0,95154 | Baseline độc lập của dự án |
| Public blend B | 0,95162 | 80% logit GM +20% logit V5.1 |
| Spearman V3/V5.1 test | 0,9993963263 | Phần lớn thứ tự giữ nguyên |
| Spearman GM/V5.1 test | 0,9928282187 | V5.1 có khác biệt với GM |
| MAE probability V3/V5.1 | 0,0005759041 | Chênh prediction trung bình |
| Max probability difference | 0,1207970738 | Có dòng thay đổi mạnh |

Full refit có lý do để cải thiện: thêm dữ liệu cho GLM/cây, map TE test được ước lượng từ
nhiều quan sát hơn, fit cuối không phải bỏ early-stopping holdout. Nhưng public tăng không
đủ xác định nguyên nhân hoặc xác nhận private tăng. Tương quan test không dùng nhãn nên không
thay thế ROC-AUC. Không được lấy AUC từng mô hình trung bình thành AUC ensemble.

Full refit V5.1 và blend B không có OOF phù hợp riêng trong artifact này. Không dùng OOF V3
hoặc stack 10-fold Grandmaster/V7.3 để gán thành OOF của chúng. Với private, chưa có private
V3 tương ứng trong hồ sơ phân tích này để kết luận full refit tốt hay xấu hơn.

## 22. Đọc notebook theo cell nào?

Cell dưới đây đánh số từ 0 như trong JSON notebook:

| Cell | Nội dung và hàm chính |
| --- | --- |
| 3 | TASK/seed/path/device/thread config |
| 5 | Input schema, set_data, đọc V3 archive, cache, matrix, blend, calibration, write CSV |
| 7 | Key bank, encoder, nhóm TE, dataframe 69 feature của cây |
| 8 | Feature GLM, khối 70/109, scaler/spline/OHE, fit_predict_glm |
| 10 | glm wrapper, nested margin, tree adapters cho LGB/XGB/Cat |
| 11 | baseline factory, refit_bank và round_pilots |
| 12 | full_refit: luồng chính sinh submission được hỏi |
| 14 | Tên các nhánh nghiên cứu dùng chung; không được TASK refit gọi |
| 15 | run dispatcher: chuẩn bị rồi full_refit và return |
| 17 | Gọi run, in đường dẫn output |

Không có EBM, ExtraTrees, neural network, rank loss, Focal loss hoặc dữ liệu ngoài trong
đường TASK='refit' này. Một số tên xuất hiện trong dispatcher dùng chung nhưng không chạy.
Không có checkpoint pretrain từ Grandmaster tham gia tạo CSV V5.1.

## 23. Những gì đã chạy để làm rõ báo cáo này

Kế thừa kiểm tra lần trước: notebook00 đã smoke qua runner trong process mới trên 512 ID
thật, EXIT0/1,088 giây; đọc lại CSV bằng process độc lập. Lượt mở rộng này không cần chạy lại
training notebook gốc. Đã đọc lại START_HERE, AGENTS, source và artifact liên quan.

Fresh process mở rộng:

```powershell
$pyE2E = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
& $pyE2E -X utf8 outputs/v51_model_analysis_20261212/inspect_e2e.py
& $pyE2E -X utf8 outputs/v51_model_analysis_20261212/audit_v51.py
```

`inspect_e2e.py`: EXIT0, 22 checks PASS, khoảng 0,266 giây nội bộ, 4.096 train/512 test thật,
seed42, NumPy/pandas, 0 estimator fits. Nó chỉ trích xuất sáu helper tiền xử lý thuần theo
whitelist AST; không chạy entry point hay model fit của notebook reference. Xác nhận 93 keys,
TE/relative blocks 70/109, unknown-key fallback, label-group exclusion và chênh grouping int8.
Counterfactual đổi nhãn chỉ phục vụ kiểm encoder, không tạo mô hình hoặc metric mới.

`audit_v51.py`: EXIT0, 114 checks PASS, khoảng 2,520 giây nội bộ ở lần mở rộng; đọc lại
299.984 ID từ ba CSV lịch sử và đủ năm seed checkpoints, đúng hai SHA pin, thang prediction,
số seed, rounds và rank correlations. Đã thêm trace prediction FULL của ID 699960.

Runtime hiện tại có NumPy/pandas; thiếu SciPy, scikit-learn và các thư viện cây. Không cài mới;
phần GLM estimator, spline/OHE/scaler execution, tree builder có sklearn splitter, GBDT,
simplex và calibration không được chạy. Có đọc source cấu hình và tài liệu thư viện để giải
nghĩa; không ghi PASS huấn luyện hoặc FULL reproduction.

Evidence cùng thư mục [outputs/v51_model_analysis_20261212](../outputs/v51_model_analysis_20261212/):
`audit.json`, `smoke_preprocessing_evidence.json`, `smoke_key_catalog.csv`,
`source_function_index.json` và hai script. Không có fixture tổng hợp mới, notebook thí nghiệm
mới, train/full-refit mới, Kaggle API/CLI/browser/push/submit. Giữ nguyên notebook/CSV/ZIP nguồn.

## 24. Những điểm cốt lõi khi giải thích lại mô hình này

V5.1 dùng feature thống kê nhiều độ phân giải để các GLM và cây nông học rủi ro giao dịch;
GLM margin được cross-fit để các nhánh offset có nền dự đoán phù hợp; nhiều seed giảm nhạy
với grouping và ngẫu nhiên; meta simplex học cách phối các đầu ra trên OOF V3; full refit
tạo test prediction từ toàn train; calibration chuyển score về probability; CSV giữ đúng ID.

Độ phức tạp lớn nằm trong feature/encoding, các lớp cross-fit và sự phối hợp giữa margin,
chuẩn hóa và meta. Số thành viên và số cây không phản ánh trực tiếp mức đa dạng. Bằng chứng
đang có xác nhận artifact, recipe và điểm public lịch sử; độ tăng AUC ngoài mẫu của toàn
chính sách full refit vẫn cần validation tương ứng.
