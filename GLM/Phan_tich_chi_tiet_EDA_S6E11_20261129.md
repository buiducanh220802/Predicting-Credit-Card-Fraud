# Phân tích chi tiết EDA thật — S6E11 / vòng nghiên cứu v3

**Ngày:** 29/11/2026. **Nguồn:** EDA.zip do người dùng chạy trên Kaggle, đối chiếu ZIP dữ liệu đã gửi. **Metric mục tiêu:** ROC-AUC. **Fallback lịch sử:** CSV Public LB 0,95219; chưa có LB của Review v2 hoặc v3 trong gói này.

## 1. Kết quả chính và quyết định hiện tại

Gói EDA đã chạy thành công trên **699.960 nhãn thật**, với LightGBM proxy **5-fold OOF, seed 2027**. AUC pooled tính lại là **0.946312371**, LogLoss **0.045811679**, AP **0.506324261**. Đây là ROC-AUC của proxy raw 24 feature, không phải accuracy và không phải điểm của ensemble GM v2.

Train/test rất gần nhau trong phép kiểm tra hiện có: adversarial OOF AUC **0,498833** trên 80.000 train + 80.000 test. Không có dấu hiệu shift rõ theo bộ kiểm tra này. Điều đó chưa loại trừ shift ở vùng hiếm, thay đổi P(y|X) hoặc khác biệt public/private.

Điểm yếu đáng ưu tiên là fraud thiếu cờ rủi ro và được xếp ở vùng score trung bình/thấp. Nhóm **0 cờ** chiếm **67,88% lỗi AUC theo fraud anchor trong fold** và **1.013/1.366 = 74,16% fraud bị bỏ ngoài top 15%**. Amount phổ biến >10 lần trong training fold chiếm **93,84% lỗi AUC tuyệt đối**; không có cơ sở để dồn mọi ngân sách vào exact-amount hiếm.

Trong 12 cặp lịch sử, `customer_age × billing_shipping_mismatch` dương 5/5 fold, macro +17,06 ppm; đây là feature đã có trong danh sách v2. Không có cặp lịch sử nào có khoảng placement 95% có điều kiện hoàn toàn dương. Các khoảng này cũng chưa mô tả toàn bộ bất định do refit và lựa chọn mô hình.

Ứng viên mới nổi bật nhất trong file, `customer_age × merchant_risk_score`, chỉ được chấm ở fold 4 và tăng +185,82 ppm. Tôi đã giữ nguyên công thức rồi dùng các cache training scope hiện có để tính bổ sung đủ 5 fold, **không fit lại boosting/neural**. Kết quả: dương **2/5**, pooled **−51,65 ppm**, LogLoss **+0,00001886**. Không ưu tiên đưa ứng viên này vào v3 ở cấu hình đã thử. Phép kiểm tra bổ sung này được ghi là **post-hoc**, không phải xác nhận độc lập.

**Quyết định:** giữ nguyên v2 và fallback Public 0,95219; chưa chốt feature/weights v3, chưa tạo submission. Bước tiếp theo có giá trị là lấy OOF v2 thật và ablation các khối hiện có trên GM-offset. Các kết quả proxy không đủ để chọn một mô hình vượt 0,95219.

## 2. Phạm vi kiểm chứng

Đã đối chiếu SHA-256 của ba CSV trong gói dữ liệu với input_manifest của Kaggle. Source EDA thực thi khớp byte với source đã gửi. OOF có đủ 699.960 ID, nhãn khớp, coverage đầy đủ và logits finite; fold assignment khớp StratifiedKFold(5, seed=2027).

Đã tính lại AUC/LogLoss/AP/Brier của OOF pooled và từng fold. Năm cache inner proxy có đúng training IDs/nhãn, không chứa held-fold IDs; các fold cache chính khớp logits OOF. Đã tái tạo 60 phép chấm của 12 cặp lịch sử và phép chấm gốc của cặp bổ sung: sai khác lớn nhất với delta AUC đã báo là **2.84e-10 ppm**, ở mức sai số số học.

Không huấn luyện lại LightGBM, GM hoặc RealMLP trong lượt phân tích này. Có fit lại các bảng residual và encoder ID dạng đếm từ training rows đúng scope; đây là phép tính thống kê nhỏ, không phải refit boosting/neural. Adversarial AUC và univariate OOF được đọc từ artifact/source; gói không lưu vector adversarial hoặc vector univariate để tính độc lập lại toàn bộ các metric đó.

| Phần theo prompt | Trạng thái và giới hạn |
|---|---|
| Chất lượng, phân phối, decimal/exact-value | Có trên train/test thật |
| Shift | Có KS/PSI/JS và adversarial 3-fold; không dùng nhãn fraud |
| ID | Domain-only AUC=1 do hai dải ID tách nhau; thêm binned ID-target OOF AUC=0,497385 |
| Đơn biến theo target | Có 24 encoder OOF; IV, rates và Wilson là mô tả full train |
| 12 cặp lịch sử | Có đủ 5 proxy folds |
| Discovery cặp/bộ ba | 83 công thức mới; file gốc chưa có công thức mới nào được chấm đủ 5 fold |
| Phân tích lỗi | Có proxy OOF; chưa có OOF GM/RealMLP thật để phân tích bất đồng |
| Ablation Ext36/EDA13 trên v2 | Chưa chạy |
| Outer3 control v2 vs candidate, seed xác nhận | Chưa chạy |
| Full refit, CSV submission, LB v3 | Chưa có |

`cached` trong proxy_metrics_by_fold phản ánh việc bước interactions gọi lại proxy đã fit. Experiments log có năm lần proxy_fit hoàn tất và fingerprint/cache đã được đối chiếu; không thấy dấu hiệu lấy cache smoke thay dữ liệu thật.

## 3. Chất lượng và shift: chưa cần sửa phân phối hay loại outlier hàng loạt

- Train: 699.960 hàng, 26 cột; test: 299.984 hàng, 25 cột.
- Không missing/Inf trong các thống kê đã ghi; không trùng 24 feature trong từng split; không có overlap hash 24 feature train–test hoặc nhóm hash có nhãn xung đột theo audit gốc.
- Fraud train: **11.689/699.960 = 1,66995%**. Bài toán mất cân bằng; AP, LogLoss bổ sung thông tin cho ROC-AUC.
- Numeric KS lớn nhất: day_of_week **0,003825**; PSI numeric lớn nhất **0,000121** ở merchant_risk_score. Categorical/boolean không có category test mới trong bảng shift; JS lớn nhất khoảng **8,26e−6** ở auth_method.
- Adversarial: 3 folds, seed 2027, 160.000 hàng cân bằng domain, 200 vòng LightGBM; AUC pooled **0,498833**. Không dùng is_fraud hoặc id làm input.

ID train 0–699.959 và test 699.960–999.943 khiến ID-only domain AUC=1 một cách cơ học. Nó không chứng minh ID dự đoán fraud. Encoder ID 20-bin, fit trong 5 training folds, có AUC **0,497385**, LogLoss **0,084921**, so constant-prior LogLoss **0,084900**. Rates theo 10 dải ID nằm khoảng 1,59%–1,73%. Đây chỉ là chẩn đoán binning; không loại trừ mọi dạng pattern ID, và ID vẫn bị loại khỏi feature.

Outlier IQR cần đọc theo loại biến. Amount có khoảng 10,11% nằm ngoài IQR fence, balance khoảng 4,15%; các tail này có thể là đặc tính thật. Đặc biệt CVV retry có Q1=Q3=0 nên **toàn bộ giá trị khác 0 bị gọi là outlier**, mặc dù đó là tín hiệu fraud mạnh. Không dùng IQR để tự động xóa/cắt các giá trị này.

## 4. Tín hiệu đơn biến: risk, velocity, CVV và authentication là trục chính

Tất cả AUC/AP dưới đây là **5-fold OOF, seed 2027, đủ 699.960 hàng**, binner/vocabulary và rates chỉ fit trên training fold. Đây là chất lượng của một encoder đơn biến, chưa phải feature importance có điều kiện trên ensemble. IV là mô tả full train, không phải điểm OOF.

| Feature | AUC OOF đơn biến | AP OOF đơn biến | IV mô tả full train |
| --- | --- | --- | --- |
| merchant_risk_score | 0.747624 | 0.045881 | 0.936417 |
| velocity_score | 0.708908 | 0.039533 | 0.748923 |
| cvv_retry_count | 0.704107 | 0.085195 | 1.0908 |
| auth_method | 0.684772 | 0.040264 | 0.588921 |
| is_new_merchant | 0.639478 | 0.031924 | 0.421146 |
| merchant_category | 0.636529 | 0.035982 | 0.336111 |
| customer_age | 0.630797 | 0.025766 | 0.275632 |
| txn_count_last_24h | 0.618777 | 0.025840 | 0.223745 |
| ip_country_mismatch | 0.571118 | 0.041914 | 0.381652 |
| hours_since_last_txn | 0.566195 | 0.022859 | 0.0813226 |
| amount_usd | 0.565084 | 0.022376 | 0.0743651 |
| is_foreign_transaction | 0.555924 | 0.032515 | 0.259622 |

Merchant risk có AUC đơn biến cao nhất; CVV có AP nổi bật hơn risk/velocity. Một biến có thể giỏi tách nhóm rủi ro cao nhỏ, nên AP và AUC không cần xếp cùng thứ tự.

Fraud rate mô tả theo CVV retries:

| CVV retries | Hàng | Fraud | Fraud rate |
|---|---:|---:|---:|
| 0 | 642.088 | 5.990 | 0,933% |
| 1 | 55.942 | 4.895 | 8,750% |
| 2 | 1.905 | 795 | 41,732% |
| 3 | 25 | 9 | 36,000% |

Không suy rằng mức 3 an toàn hơn mức 2: mức 3 chỉ có 25 hàng, bất định lớn. Merchant risk tăng từ khoảng 0,085% fraud ở quantile bin thấp nhất lên 7,261% ở bin cao nhất; velocity từ 0,039% lên 6,298%. Các đường có irregularities cục bộ, nên chưa áp monotonic constraints chỉ từ đồ thị marginal.

Customer age là tín hiệu đáng kể (AUC 0,630797), không chỉ merchant/velocity. Hours có fraud rate 3,586% ở bin thấp nhất rồi chủ yếu quanh 1,3%–1,6% ở các bin sau. Amount không tăng đều theo rủi ro: hai bin cao nhất có rates khoảng 3,449% và 2,392%. Điều này hỗ trợ kiểm tra biểu diễn mềm/spline thay vì giả định một luật tuyến tính duy nhất; v2 đã có các biểu diễn này nên chưa phải một candidate mới.

![Target patterns](figures/05_target_patterns.png)

### Category và boolean

Auth method phân biệt khá rõ: No Authentication **6,445%** fraud; 3D Secure **1,475%**; OTP **1,407%**; PIN **0,868%**; Biometric **0,500%**. Merchant category: Gift Cards **7,297%**, Crypto Exchange **6,528%**, Gaming **5,512%**, Electronics **3,083%**, trong khi Online Retail/Groceries khoảng **1,11%**. Đây là rates full train, không phải tác động nhân quả.

Các level categorical gốc không thuộc loại cực hiếm: level nhỏ nhất trong những category này vẫn có hàng nghìn dòng (Crypto Exchange 5.285). Cardinality hiếm đáng chú ý hơn nằm ở exact numeric keys và các tổ hợp.

| Flag | Hàng True | Fraud rate True | Fraud rate False | Risk ratio True/False | Tỷ lệ fraud có flag |
| --- | --- | --- | --- | --- | --- |
| is_foreign_transaction | 12098 | 12.572% | 1.478% | 8.50514 | 13.012% |
| is_new_merchant | 106720 | 4.734% | 1.119% | 4.23132 | 43.220% |
| used_vpn | 23665 | 6.550% | 1.499% | 4.36884 | 13.260% |
| ip_country_mismatch | 11312 | 16.496% | 1.426% | 11.5645 | 15.964% |
| billing_shipping_mismatch | 9054 | 12.989% | 1.522% | 8.53609 | 10.061% |
| is_ai_generated_scam_attempt | 2299 | 15.224% | 1.625% | 9.36696 | 2.994% |

Flag AI scam có fraud rate True 15,224% nhưng chỉ bao phủ khoảng 2,994% tổng fraud; is_new_merchant có rate thấp hơn 4,734% nhưng bao phủ 43,22% fraud. Không xếp feature chỉ bằng risk ratio. Tương tự, card_type đơn biến gần ngẫu nhiên (AUC 0,509077) nhưng cặp txn_count × card_type lại có tín hiệu residual, nên không bỏ cột chỉ vì univariate AUC thấp.

## 5. Exact-value: nền tảng hợp lý, hiệu quả contrast-TE chưa được đo

| Feature | Unique train | Median support trong train | Tỷ lệ hàng support 1–3 trong train |
|---|---:|---:|---:|
| amount_usd | 13.387 | 241 | 1,275% |
| hours_since_last_txn | 3.633 | 779 | 0,164% |
| distance_from_home_km | 4.365 | 419 | 0,140% |
| account_balance_usd | 43.317 | 74 | 5,202% |
| velocity_score | 666 | 2.121 | 0,009% |
| merchant_risk_score | 950 | 1.784 | 0,022% |

Những biến có độ phân giải hữu hạn và lặp lại nhiều lần. Điều đó làm exact/digit statistics và smoothing có cơ sở để kiểm tra. Chưa suy từ số unique rằng exact-value chắc chắn tăng AUC, hoặc contrast m=5−m=100 mang tín hiệu độc lập với TE hiện có.

Support tính **trong test** thường thấp hơn trong train vì test ít hàng hơn; không dùng chênh lệch đó như bằng chứng shift. Tôi đã tính thêm độ phủ test bằng count fit trên **toàn train**, chỉ để chẩn đoán không dùng nhãn:

| Feature | Test key unseen | Unseen fraction | Median train support ở test |
| --- | --- | --- | --- |
| amount_usd | 1617 | 0.539% | 240 |
| hours_since_last_txn | 159 | 0.053% | 773 |
| distance_from_home_km | 129 | 0.043% | 417 |
| account_balance_usd | 6668 | 2.223% | 74 |
| velocity_score | 12 | 0.004% | 2121 |
| merchant_risk_score | 13 | 0.004% | 1784 |

Trong test có đúng một amount 9,982 tại id=962974, bị làm tròn về cent key 998 giống 9,98. Raw numeric vẫn phân biệt được hai giá trị. Đây là chi tiết precision để audit, không phải bằng chứng chọn thêm chữ số từ dữ liệu test. Mọi lựa chọn độ phân giải phải đánh giá bằng train/OOF.

## 6. Proxy OOF: một mốc phân tích lỗi hợp lệ trong phạm vi đã kiểm tra

| Fold | Validation rows | Fraud | ROC-AUC | LogLoss | AP |
| --- | --- | --- | --- | --- | --- |
| 0 | 139992 | 2337 | 0.948577 | 0.044787 | 0.523163 |
| 1 | 139992 | 2338 | 0.947380 | 0.045711 | 0.504834 |
| 2 | 139992 | 2338 | 0.945325 | 0.046707 | 0.488942 |
| 3 | 139992 | 2338 | 0.946677 | 0.045645 | 0.512188 |
| 4 | 139992 | 2338 | 0.943700 | 0.046209 | 0.502760 |

Pooled AUC **0,946312371**; macro mean fold AUC **0,946331672**. Chênh lệch khoảng **19,30 ppm** là do pooled AUC có so sánh giữa các hàng được dự đoán từ fold model khác nhau. Hai đại lượng không cần bằng nhau. Fold AUC dao động 0,943700–0,948577; đây không phải năm thí nghiệm độc lập vì các tập train chồng lấn.

LogLoss proxy **0,045812** so constant-prior **0,084900**. AP **0,506324** khác precision ở một ngưỡng cụ thể. Mean probability **1,661996%** gần prior **1,669953%**, tổng xác suất khoảng **11.633,31** so 11.689 fraud. Mean gần prior chưa xác nhận calibration theo từng vùng: các decile score thấp đang có mean p cao hơn rate thực tế trong OOF.

Đây là raw proxy 400 vòng trên 24 cột; nó không có toàn bộ GLM/exact/spline/neural/stack của GM v2. Không lấy khoảng cách 0,946312 OOF với 0,95219 Public LB để kết luận v2 giảm điểm hoặc proxy cần phải đạt mức LB đó.

Nếu review top 15% giao dịch **trong từng held fold**, có **10.323 fraud** được đưa vào review và **1.366 fraud** ở ngoài: recall **88,314%**, precision **9,832%**, khoảng 104.995 giao dịch cần review. Đây là một chẩn đoán ranking, không phải threshold đã chọn để triển khai.

## 7. Nhóm lỗi quan trọng: fraud ít dấu hiệu và score khoảng 50–90%

### Theo score band

| Score band | Giao dịch | Fraud | Fraud rate | Tỷ trọng lỗi AUC |
| --- | --- | --- | --- | --- |
| 0-50% | 349980 | 171 | 0.049% | 17.085% |
| 50-90% | 279980 | 1844 | 0.659% | 60.269% |
| 90-99% | 63000 | 5187 | 8.233% | 22.031% |
| 99-100% | 7000 | 4487 | 64.100% | 0.616% |

Fraud trong 90% score thấp chỉ gồm 2.015 ca (17,24% fraud) nhưng tạo **77,35% lỗi AUC theo fraud anchor trong fold**. Nhóm 50–90% một mình tạo **60,27% lỗi**; đây là vùng rộng có nhiều fraud không quá rõ để mô hình đẩy vào top.

**Đây là phân rã lỗi hiện tại, không phải phân rã lợi ích của một candidate.** Chưa có prediction v2/reference đầy đủ để kiểm tra câu “97% lợi ích nằm ở 90% score thấp” của so sánh lịch sử. Không chuyển tỷ lệ 77,35% sang tỷ lệ mức tăng dự kiến.

### Theo số cờ rủi ro

| Số cờ | Giao dịch | Fraud | Fraud rate | Tỷ trọng lỗi AUC | Fraud ngoài top15% |
| --- | --- | --- | --- | --- | --- |
| 0 | 549155 | 3870 | 0.705% | 67.881% | 1013 |
| 1 | 137966 | 4981 | 3.610% | 28.789% | 331 |
| 2 | 11455 | 2082 | 18.175% | 3.091% | 22 |
| 3 | 1268 | 658 | 51.893% | 0.230% | 0 |
| 4 | 112 | 94 | 83.929% | 0.009% | 0 |
| 5 | 4 | 4 | 100.000% | 0.000% | 0 |

Nhóm 0 cờ có fraud rate thấp 0,705% nhưng số lượng rất lớn, vẫn có 3.870 fraud và gánh 67,88% lỗi AUC. Ngược lại, 3–5 cờ tạo nhóm rủi ro cao, phần lớn đã được xếp cao. Nhóm 5 cờ có bốn hàng đều fraud; không suy quy luật ổn định từ bốn mẫu.

`flag_sum` đã có trong Ext36 domain và RealMLP. EDA này hướng đến việc **kiểm tra lỗi có điều kiện trên nhóm 0 cờ**, không đề xuất thêm một cột flag_sum trùng lặp hoặc dùng nhãn validation để tạo gate.

### Theo support exact amount

| Support cent trong train fold | Giao dịch | Fraud | Fraud rate | Tỷ trọng lỗi AUC | Fraud ngoài top15% |
| --- | --- | --- | --- | --- | --- |
| unseen | 4444 | 162 | 3.645% | 1.148% | 17 |
| 1-3 | 9039 | 293 | 3.242% | 1.141% | 12 |
| 4-10 | 15813 | 535 | 3.383% | 3.868% | 50 |
| >10 | 670664 | 10699 | 1.595% | 93.844% | 1287 |

Unseen/rare amount có fraud rate cao hơn nhóm phổ biến trong thống kê này, nhưng >10 support chiếm 95,81% hàng và 91,53% fraud, nên gánh **93,84% lỗi tuyệt đối** và 1.287/1.366 fraud ngoài top15%. Không loại bỏ rare-key smoothing; cũng không giả định smoothing hiếm là nơi còn nhiều AUC nhất. Cần đo delta riêng của một thay đổi trên các nhóm này.

### Dấu hiệu của fraud bị bỏ ngoài top15%

| Nhóm | Hàng | Không cờ | CVV=0 | Median velocity | Median risk | Median age | Median amount |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fraud_outside_top15 | 1366 | 74.158% | 91.142% | 21.7 | 38.2 | 56 | 28.7 |
| fraud_inside_top15 | 10323 | 27.676% | 45.965% | 27.3 | 46.8 | 62 | 31.33 |
| clean_inside_top15 | 94672 | 47.706% | 71.871% | 24.7 | 43.1 | 59 | 30.14 |
| clean_outside_top15 | 593599 | 84.252% | 95.697% | 17.6 | 32.5 | 51 | 26.83 |

Trong 1.366 fraud bị bỏ sót theo tiêu chí này, **91,14% có CVV=0**, **74,16% không có cờ**, median velocity 21,7 và merchant risk 38,2 — thấp hơn fraud được xếp vào top15%. Khoảng 87,92% các ca bỏ sót vẫn dùng 3D Secure/OTP/PIN/Biometric. Vấn đề không chỉ là nhóm có dấu hiệu nguy hiểm hiển nhiên; cần kiểm tra các tương tác/biểu diễn có điều kiện mà GM còn bỏ sót.

![Error concentration](figures/02_error_concentration.png)

## 8. 12 cặp lịch sử: 4 cặp mean dương, 8 cặp mean âm trên proxy

Các delta sau là **raw proxy + bảng Newton có hệ số cố định 1 so với raw proxy**, trên từng held fold. Không phải ablation feature trong XGB/CatBoost offset của v2. `ΔLL ×1e6` âm là LogLoss giảm.

| Cặp lịch sử | Macro ΔAUC ppm | Dương / fold | ΔLL ×1e6 |
| --- | --- | --- | --- |
| txn_count_last_24h × card_type | +34.65 | 4/5 | +1.732 |
| merchant_risk_score × billing_shipping_mismatch | +17.66 | 4/5 | -5.170 |
| customer_age × billing_shipping_mismatch | +17.06 | 5/5 | -2.066 |
| velocity_score × billing_shipping_mismatch | +5.31 | 3/5 | -0.667 |
| cvv_retry_count × card_type | -3.33 | 3/5 | -0.479 |
| prior_disputes × is_new_merchant | -3.82 | 3/5 | +0.730 |
| channel × billing_shipping_mismatch | -5.74 | 2/5 | +2.974 |
| device_type × is_new_merchant | -6.41 | 3/5 | +3.345 |
| account_balance_usd × billing_shipping_mismatch | -9.80 | 1/5 | +3.131 |
| device_type × used_vpn | -10.40 | 2/5 | +0.835 |
| hours_since_last_txn × ip_country_mismatch | -13.16 | 2/5 | +2.017 |
| account_balance_usd × is_foreign_transaction | -13.45 | 1/5 | +12.930 |

Ba cặp nên audit trước trên GM là txn_count × card_type, merchant_risk × billing mismatch và customer_age × billing mismatch. Cặp thứ ba dương đều nhưng hiệu ứng nhỏ. Cặp txn_count × card_type có fold 0 **−68,51 ppm**, dù mean dương lớn nhất; chưa gọi nó ổn định chỉ từ mean.

Tôi đã tái tạo prediction correction của cả 12 cặp và tính pooled delta. Top ba lần lượt là **+35,78**, **+18,76**, **+17,97 ppm**; khoảng placement 95% có điều kiện tương ứng **[−20,70;92,26]**, **[−5,66;43,18]**, **[−2,71;38,64] ppm**. Các khoảng đều chứa 0 và chưa gồm refit/selection/CV dependence; không có cơ sở khẳng định đã chứng minh mức tăng.

Các cặp âm là tín hiệu để ưu tiên ablation, không phải bằng chứng bỏ tám cặp sẽ tăng tổng AUC. V2 dùng GM residual, rediscovery và mô hình L2 học hệ số phi tuyến; các feature có thể tương tác. Delta của các correction riêng lẻ không cộng được thành delta ensemble.

![Historical pair stability](figures/03_locked_pair_stability.png)

## 9. Discovery mới đang chọn nhiều pattern không tổng quát tốt

File gốc có **149 dòng chấm tương tác**, gồm **95 công thức khác nhau**. Trong đó 12 cặp lịch sử được chấm đủ 5 fold; **83 công thức mới chưa có công thức nào đủ 5 fold**. 89 lượt chấm công thức mới chỉ có **16 lượt dương (17,98%)**; mean delta trên những lượt được chấm là **−48,99 ppm**. Đây không phải pooled delta của một policy ensemble.

Xét 90 lượt được training discovery lựa chọn (gồm một lượt trùng cặp lịch sử), chỉ **17 lượt dương**. Cross-half training gain không đảm bảo held-fold gain. Nguyên nhân có thể gồm sample noise của số fraud ít, 276 cặp được scan, cardinality/tensor cao hơn, residual from model khác train size/rounds và khác loss dùng screen. Chưa phân tách được định lượng từng nguyên nhân.

Cross-half ranking bên trong training dùng p_fit từ inner OOF của toàn scope training. Những base models có tập train chia sẻ nhau; vì vậy đó là heuristic fitting, không phải một validation độc lập thứ hai. Nhãn outer-held fold vẫn bị loại khỏi toàn bộ bước fit/discovery đã kiểm tra.

Bảng bộ ba trừ main effects trên ba trục, nhưng có thể còn tương tác bậc hai. Chưa có đối chứng loại toàn bộ lower-order interactions để định lượng tín hiệu bậc ba riêng biệt.

Proxy p_fit bên trong scope dùng 250 vòng và train khoảng 373.312 hàng/model; z_query gốc dùng 400 vòng trên 559.968 hàng. Chênh lệch này có thể làm residual/correction scale không chuyển hoàn toàn; đây là một khả năng từ code, chưa được ablate. Không coi mọi delta âm là chứng minh cặp đó vô ích trong GM.

### Kiểm tra bổ sung cặp age × merchant risk

Chọn đúng một công thức nổi bật nhất để mở rộng kiểm tra, đăng ký trước khi tính các fold còn thiếu. Đây vẫn là **post-hoc**, vì đã nhìn kết quả scan và đã biết fold 4 tốt. Không đổi smoothing/support/clip/hệ số hay thử lại weight để cứu kết quả.

| Fold | ΔAUC ppm | ΔLogLoss | Cell có support |
| --- | --- | --- | --- |
| 0 | -243.03 | +0.00005818 | 92 |
| 1 | +46.76 | +0.00000063 | 93 |
| 2 | -63.45 | +0.00000798 | 92 |
| 3 | -182.74 | +0.00006554 | 92 |
| 4 | +185.82 | -0.00003804 | 94 |

Đủ 5 fold: AUC **0,946260722**, pooled delta **−51,649 ppm**, LogLoss **0,045830538** (tăng **0,00001886**), AP **0,506085870**. Chỉ 2/5 fold dương. Khoảng placement có điều kiện **[−144,85;41,55] ppm**, chưa chứng minh harm nhưng không ủng hộ chọn ứng viên này ở cấu hình hiện tại.

Phân rã pooled delta cho thấy correction giúp fraud ở nửa score thấp **+44,81 ppm**, đồng thời làm hại nhóm 50–90% **−62,89 ppm** và các band cao hơn. Riêng nhóm 0 cờ đóng góp **−50,66 ppm**. Sửa được một nhóm khó không đồng nghĩa cải thiện ranking toàn cục.

Spearman của update mới với ba update cũ chỉ khoảng 0,0008–0,0496 trong proxy OOF. Tương quan thấp vẫn đi cùng delta âm; không dùng diversity/correlation như điều kiện đủ để thêm nhánh/feature.

![Post-hoc check](figures/04_posthoc_pair_check.png)

## 10. Ứng viên và hướng tiếp theo phù hợp với v2

Chưa có bằng chứng để thêm một feature mới vào champion. Danh sách quyết định cụ thể nằm trong candidate_decisions.csv, tách control, ablation, audit cặp sẵn có và ứng viên giảm ưu tiên. Không dùng test shift/coverage để xếp hạng các phương án đó.

Thứ tự thực hiện có cơ sở:

1. **Lấy OOF v2 thật hoặc chạy một outer fold v2 đúng scope.** Khi đó mới biết các lỗi của raw proxy còn tồn tại ở GM và có vector GM/RealMLP để đo bất đồng. Không mặc định toàn bộ 67,88% lỗi 0-cờ chuyển sang v2.
2. **Tầng sàng lọc rẻ trên cùng outer fold, dùng lại đúng nested L1.** So control với bỏ EDA, bỏ auxiliary4, bỏ contrastTE12; nếu capacity cho phép, screen nốt domain/group-z/frequency và bỏ cả Ext36. Giữ weights, seeds, training rows và hyperparameters. Ưu tiên này dựa vào khoảng trống bằng chứng/chi phí, chưa phải thứ hạng AUC đã đo.
3. **Refit nhánh đúng.** Bỏ EDA cần refit offset-XGB/CAT/LGB; bỏ nhóm Ext36 ảnh hưởng XGB/CAT. Các nhánh độc lập giữ prediction control. Không dùng permutation/drop-column inference thay cho refit.
4. **Kiểm tra cặp đã có trước khi thêm cột.** Ba cặp dương ở trên đã nằm trong LOCKED_12; v2 rediscover còn có thể tự chọn age × risk. Kiểm tra eda_pairs.json từng scope để tránh thêm duplicate. Tree/spline cũng có thể đã học một phần tương tác.
5. **Khóa shortlist rồi áp dụng selection_rule gốc.** Outer3 seed 2027 của v2 vs candidate, đủ coverage, pooled ≥30 ppm, macro ≥20 ppm, dương 3/3 và giới hạn LogLoss/AP; chỉ một winner đi qua Outer3 seed 9173. Các ngưỡng không được chỉnh theo EDA này.

Hợp đồng Ext36 cần giữ: domain 0–9, group-z 10–15, auxiliary 16–19, contrast **20,22,24,26,27,29,30,31,32,33,34,35**, frequency **21,23,25,28**. Contrast và frequency xen kẽ. Mọi mask/schema mới phải vào config, fingerprint và regression tests. Không giảm chi phí bằng cách nạp cache chỉ vì trùng số dòng.

Chưa cần thử thêm nhiều bộ ba: phần lớn công thức mới hiện có số đo âm và coverage không đủ. Cũng chưa có bằng chứng để tăng epoch/depth hoặc thay weights. Ưu tiên đo phần dư thật của GM và bớt feature không hữu ích nếu ablation xác nhận.

## 11. Chi phí đã quan sát và giới hạn

| Giai đoạn | Giây đã log |
| --- | --- |
| input_validation | 3.43744 |
| profile | 3.92724 |
| shift | 18.3651 |
| univariate | 16.9036 |
| proxy | 92.7891 |
| interactions | 241.092 |

Tổng các stage cấp cao **376,51 giây ≈ 6 phút 16,5 giây** trên lần Kaggle này, chưa gồm mọi thao tác ngoài stage. Không cộng chồng các dòng proxy_fit/inner_fit vào tổng vì chúng đã nằm trong stage cha. Log không có dòng failed. Đây là thời gian EDA proxy, không dự báo runtime full nested GM.

Trong lượt phân tích này không fit lại LightGBM/GM/RealMLP, chỉ kiểm tra artifact, tính metric/rank, tái tạo bảng residual và thêm một diagnostic pair từ cache. Quy trình vẫn cần được xác nhận trên v2; chưa có seed thứ hai, GM ablation, full refit, GPU parity hoặc LB mới.

Giới hạn phương pháp: các train folds chồng lấn, pooled scores đến từ các fitted models khác nhau, nhiều công thức được thử/chọn, cross-half discovery không tạo dataset độc lập. Khoảng placement ở đây cố định fitted scores và không phải đầy đủ uncertainty của quy trình tìm v3.

**Fallback Public 0,95219 vẫn được giữ.** Không có selected_config hoặc submission mới được tạo từ EDA này.

## 12. Tệp để kiểm tra lại

- analysis_summary.json và analysis_provenance.json: kiểm tra dữ liệu, source, cache, metric và phạm vi.
- reconstructed_pair_metrics_by_fold.csv / reconstructed_pair_pooled_metrics.csv: toàn bộ 13 cặp được tái tạo, gồm một cặp post-hoc.
- posthoc_pair_registration.json: ghi rõ lúc nào, vì sao và cấu hình nào được khóa trước phép kiểm tra bổ sung.
- error_group_summary.csv: tách within-group AUC, pooled loss attribution và macro within-fold loss attribution.
- rank_error_profiles.csv / rank_error_category_profiles.csv: đặc trưng của fraud bị xếp thấp và clean bị xếp cao.
- exact_key_test_coverage_diagnostic.csv: train-fitted support ở test, chỉ dùng chẩn đoán.
- candidate_decisions.csv: lựa chọn bước thử tiếp và các duplicate/ứng viên giảm ưu tiên.
- figures/: 5 hình dùng số đo thật, có scope ngay trên hình.
- analyze_outputs.py và make_figures.py: tái tạo metric chính và các hình từ EDA.zip + ZIP dữ liệu; không có lệnh fit boosting/neural.

## Phụ lục: toàn bộ đơn biến

| Feature | AUC OOF đơn biến | AP OOF đơn biến | IV mô tả full train |
| --- | --- | --- | --- |
| merchant_risk_score | 0.747624 | 0.045881 | 0.936417 |
| velocity_score | 0.708908 | 0.039533 | 0.748923 |
| cvv_retry_count | 0.704107 | 0.085195 | 1.0908 |
| auth_method | 0.684772 | 0.040264 | 0.588921 |
| is_new_merchant | 0.639478 | 0.031924 | 0.421146 |
| merchant_category | 0.636529 | 0.035982 | 0.336111 |
| customer_age | 0.630797 | 0.025766 | 0.275632 |
| txn_count_last_24h | 0.618777 | 0.025840 | 0.223745 |
| ip_country_mismatch | 0.571118 | 0.041914 | 0.381652 |
| hours_since_last_txn | 0.566195 | 0.022859 | 0.0813226 |
| amount_usd | 0.565084 | 0.022376 | 0.0743651 |
| is_foreign_transaction | 0.555924 | 0.032515 | 0.259622 |
| used_vpn | 0.548121 | 0.024391 | 0.153674 |
| billing_shipping_mismatch | 0.543116 | 0.029255 | 0.202497 |
| prior_disputes | 0.530987 | 0.018941 | 0.0294758 |
| account_balance_usd | 0.515438 | 0.017575 | 0.00589652 |
| is_ai_generated_scam_attempt | 0.512409 | 0.020939 | 0.0649799 |
| card_age_months | 0.511062 | 0.017289 | 0.00462112 |
| card_type | 0.509077 | 0.017134 | 0.00261501 |
| channel | 0.506845 | 0.016994 | 0.00187152 |
| distance_from_home_km | 0.502066 | 0.016869 | 0.00228747 |
| time_of_day_hour | 0.501809 | 0.016734 | 0.00217715 |
| device_type | 0.501655 | 0.016574 | 0.00126943 |
| day_of_week | 0.501342 | 0.016855 | 0.00131429 |

## Phụ lục: cách đọc attribution AUC

Với mỗi fraud, placement là tỷ lệ negative được nó xếp cao hơn, cộng nửa trọng số cho ties. AUC là trung bình placement. Loss của fraud là 1−placement; cộng loss của fraud thuộc nhóm rồi chia tổng fraud cho ra đóng góp lỗi **toàn cục**, bao gồm so sánh với clean ngoài nhóm. Với bảng macro, làm riêng trong mỗi validation fold rồi trung bình năm fold.

Within-group AUC chỉ so fraud/clean cùng nhóm, nên không thay thế đóng góp lỗi toàn cục. Share lỗi hiện tại, share delta của candidate và fraud rate cũng là ba đại lượng khác nhau.
