# Xử lý dữ liệu đầu vào của M và C68

Ngày đối chiếu: **12/12/2026**. Mục tiêu của bản này là giúp bạn theo được một giao dịch từ CSV gốc đến các cột mà từng mô hình thật sự nhận. Bản đi cùng: [Bản 2 — Các mô hình lẻ bên trong M và C68](07_BAN_2_MODELS_LE_M_VA_C68.md).

**Cách đọc:** đọc mục 1–3 để nắm ngôn ngữ chung, rồi đọc riêng phần M hoặc C68. Bảng ở mục 6 dùng để tra khi quên một feature đi vào mô hình nào. Không cần nhớ tất cả tên cột ngay lần đầu.

Mọi số liệu giao dịch và phép tính được gọi là **minh họa** đều là giả định. Chúng giải thích cơ chế, không phải lời giải thích được trích từ một mô hình đã fit.

Mục lục: [Nguồn](#sources) · [1. CSV gốc](#raw) · [2. Một dòng biến thành gì?](#example) · [3. Phạm vi học dữ liệu](#scope) · [4. M](#m) · [5. C68](#c68) · [6. Bảng đầu vào từng model](#routing) · [7. Fold và nhãn](#folds) · [8. Ghép và xuất](#export) · [9. Những chỗ dễ nhầm](#pitfalls) · [10. Cách thuyết trình](#talk) · [11. Kiểm chứng](#checks).

<a id="sources"></a>
## Nguồn và quy ước

- **M[n]**: [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), JSON cell 6, chuỗi `ORIGINAL_CELLS[n]`. Bản trích để đọc: [M_cells.txt](./_audit/deepdive_20261212/M_cells.txt).
- **C[n]**: cell n của [notebook nguồn C68](../../outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb). Bản trích: [C68_cells.txt](./_audit/deepdive_20261212/C68_cells.txt).
- Cell được đếm từ 0, có tính Markdown. Các nguồn này được đọc để mô tả; không thực thi notebook huấn luyện trong lượt viết tài liệu.

**Fit/reference** là tập dùng để học một phép biến đổi; **query/apply** là tập cần áp dụng phép biến đổi đó. Trong một outer fold, reference là phần train còn lại, còn query có thể là validation hoặc test. Khi nói “dùng nhãn” dưới đây, nhãn đang xét là `is_fraud`.

<a id="raw"></a>
## 1. Bắt đầu từ ba CSV

| File | Kích thước đã kiểm ở audit dữ liệu | Vai trò |
|---|---:|---|
| `train.csv` | 699.960 dòng, 26 cột | ID, 24 predictor và nhãn `is_fraud` |
| `test.csv` | 299.984 dòng, 25 cột | ID và 24 predictor |
| `sample_submission.csv` | 299.984 dòng, 2 cột | Tập ID, thứ tự và schema đầu ra |

Nguồn: [train](../../data/train.csv), [test](../../data/test.csv), [sample](../../data/sample_submission.csv); kết quả đọc trước đây trong [data_profile.json](./_audit/data_profile.json). Lượt viết tài liệu này không quét lại toàn bộ CSV và không huấn luyện.

| Nhóm | Các cột |
|---|---|
| 6 biến số thực | `amount_usd`, `account_balance_usd`, `hours_since_last_txn`, `distance_from_home_km`, `velocity_score`, `merchant_risk_score` |
| 7 biến số nguyên | `customer_age`, `card_age_months`, `txn_count_last_24h`, `cvv_retry_count`, `prior_disputes`, `day_of_week`, `time_of_day_hour` |
| 5 biến loại | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| 6 cờ | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` |

Nguồn: M[4], C[6]. Tên velocity/risk gợi ý vai trò, nhưng workspace không cung cấp đầy đủ công thức nghiệp vụ sinh các điểm đó. Không tự diễn giải chúng thành điểm từ một dịch vụ bên ngoài.

`id` dùng để nhận diện và ghép dòng; `is_fraud` là đáp án ở train. Chúng không nằm trong danh sách predictor của các recipe đang mô tả. Không có bước tạo lịch sử giao dịch theo một customer ID trong các pipeline này.

**Dữ liệu thiếu:** audit cũ ghi nhận train/test không có missing; C68 có assert kiểm tra điều này. Vì thế không nên thuyết trình rằng dự án đã xây một bộ imputation tổng quát cho mọi dữ liệu mới. Những nhánh xử lý category chưa gặp chỉ giải quyết những trường hợp cụ thể. (Nguồn: C[6], M[4–6].)

<a id="example"></a>
## 2. Một giao dịch biến thành nhiều góc nhìn

Giả sử giao dịch T có số tiền **120,49 USD**, merchant là Online Retail, giờ **23**, có **7** giao dịch trong 24 giờ, velocity **30** và CVV thử lại **2** lần. Đây chỉ là một phần schema để minh họa.

| Góc nhìn | Ví dụ thông tin tạo thêm | Câu hỏi được biểu diễn |
|---|---|---|
| Giá trị gốc | amount = 120,49 | Giao dịch lớn đến đâu? |
| Biến đổi số | `log1p(amount)` | Mức lớn trên thang nén là bao nhiêu? |
| Chữ số | phần lẻ = 49, chữ số hàng phần mười = 4 | Dạng số có đặc điểm gì? |
| Tần suất | số dòng reference có cùng một khóa | Dạng giao dịch này phổ biến đến đâu? |
| Target encoding | fraud rate đã làm trơn theo một khóa | Nhóm tương tự có tỷ lệ fraud ra sao trong reference? |
| Group z-score | độ lệch amount so với nhóm merchant | Số tiền này khác nhóm đến mức nào? |
| Surprise | velocity thực tế trừ velocity được dự đoán | Giao dịch lệch khỏi một quan hệ đã học bao nhiêu? |

Các hàng trên là **feature**, chưa phải các phiếu dự đoán độc lập của ensemble. Một classifier đọc nhiều cột như vậy để tạo một prediction.

<a id="scope"></a>
## 3. Có ba loại xử lý, với ba yêu cầu khác nhau

| Loại | Ví dụ | Phạm vi cần giữ đúng |
|---|---|---|
| Chỉ phụ thuộc chính dòng | Log, tỷ lệ, chữ số, cờ clean | Có thể tính riêng cho từng dòng |
| Phụ thuộc các dòng khác, không dùng fraud label | Vocabulary, count, mean/std, spline knots, regressor phụ | Học map/thống kê trên reference rồi áp sang query |
| Phụ thuộc fraud label | Target encoding, local fraud rate, classifier | Giữ nhãn held-out ngoài phép fit; dùng crossfit khi cần feature cho training |

Một regressor học dự đoán velocity vẫn là mô hình có học. Tuy nhiên, mục tiêu của nó là một predictor đã quan sát, không phải nhãn fraud. Phân biệt này giúp đếm đúng mô hình fraud và hiểu đúng rủi ro dùng nhãn.

<a id="m"></a>
## 4. Luồng xử lý của M

### 4.1. Đọc số và đọc chuỗi phục vụ chữ số

M đọc dữ liệu số để train, đồng thời giữ biểu diễn chuỗi của sáu biến số thực để tách chữ số. Quy ước chính xác trong M là: amount, balance, hours và distance có hai chữ số thập phân; velocity và merchant risk có một chữ số. Biểu diễn chuỗi cũng được dùng để lấy tiền tố và độ dài. (Nguồn: M[4–5].)

Với amount = 120,49, các cách nhìn có thể gồm phần nguyên 120, phần lẻ 49, chữ số phần mười 4 và giá trị bỏ một chữ số cuối 1204. Đây là các khóa khác nhau; không gọi tất cả là “phần thập phân”.

### 4.2. Từ giá trị thành 102 khóa

M tạo **24 khóa raw + 64 khóa digit + 14 khóa joint = 102 khóa**. Khóa joint ghép hai thông tin, chẳng hạn hai category hoặc category với một dạng số; source có danh sách cố định. Các khóa được factorize thành mã để tra thống kê. (Nguồn: M[5].)

Vocabulary factorize ở bước này được xây từ toàn bộ train, không dùng nhãn, với thứ tự gặp trong train. Test có giá trị chưa gặp được gán mã ngoài tập đã biết. Phạm vi này khác việc các thống kê nhãn phía sau được học trong fold; không gộp hai bước thành “mọi preprocessing đều fit trong outer fold”.

M còn tạo **16 cột pooled encoding**: 12 từ nhóm bốn cột hai chữ số thập phân và 4 từ nhóm hai cột một chữ số. Cộng với 102 TE theo khóa thành **118 cột TE/gen**. Pooled nghĩa là chia sẻ một thống kê giữa nhiều trường có dạng chữ số liên quan, sau đó điều chỉnh theo từng trường. (Nguồn: M[5–6].)

### 4.3. Target encoding: thay khóa bằng một tỷ lệ có làm trơn

Công thức giải thích đơn giản cho một khóa k:

```text
rate(k) = (số fraud trong nhóm k + m × fraud_rate_reference)
          / (số dòng nhóm k + m)
```

**Ví dụ minh họa:** nhóm có 100 dòng, 3 fraud, reference fraud rate 2%, m = 20. Khi ấy rate = (3 + 20 × 0,02)/(100 + 20) = **2,833%**. Nhóm ít dòng bị kéo mạnh hơn về mức nền, tránh tin tuyệt đối một nhóm hiếm.

M dùng m = 20 cho khóa raw/digit, m = 50 cho joint. Pooled encoding có hai mức làm trơn 50 và 2000. Kết quả rate được clip rồi đổi logit. Những con số này thuộc recipe M, không áp nguyên sang C68. (Nguồn: M[6].)

**Training:** chia inner 5-fold để dòng training nhận TE từ phần không chứa block của nó. **Validation/test:** tra thống kê từ toàn outer-fit. Việc chia inner ở M được thực hiện theo từng khóa và RNG tiến qua các lần gọi; không mặc định tất cả khóa dùng chung đúng một partition.

### 4.4. KCNT: tần suất, không phải fraud rate

KCNT đếm số lần một khóa xuất hiện rồi lấy `log1p`, có chuẩn hóa theo kích thước reference. Training trừ đóng góp của chính dòng đó; query dùng count từ reference. Không cần nhãn fraud để tạo cột này. (Nguồn: M[6].)

Ví dụ: một số tiền hoặc cặp category rất hiếm có thể được biểu diễn khác một mẫu phổ biến. Việc “hiếm” có giúp phân loại hay không phải do classifier học và kiểm chứng.

### 4.5. Bộ riêng cho GLM: spline, one-hot, TE, count và hinge

GLM không đọc nguyên bảng gốc theo một đường thẳng. M tạo spline bậc 3 với 10 quantile knots cho chín cột số được chọn; một số cột trước đó được đổi log. Category được one-hot, các cột cần thiết được chuẩn hóa, rồi ghép TE, count và hinge trên TE. (Nguồn: M[6].)

Spline biến một giá trị số thành nhiều hàm cơ sở để GLM học được đường cong. Hinge có dạng `max(0, x−k)`, cho phép thay đổi độ dốc tại một ngưỡng. Các knots, ngưỡng và scaler cần được học từ reference của lần fit tương ứng. GLM F01e **không nhận khối AUX** ở dưới.

### 4.6. AUX: hai regressor phụ và sáu độ lệch theo nhóm

Hai LightGBM regressors dự đoán velocity và log-amount từ các predictor khác, bỏ chính mục tiêu khỏi input. Inner 5-fold tạo prediction cho training; query nhận prediction từ các fit tương ứng. Việc chia ở đây dùng nhãn giả toàn 0, không stratify theo fraud. (Nguồn: M[6].)

Mỗi mục tiêu tạo prediction và actual−prediction: **4 cột**. Ví dụ minh họa: velocity thực tế 30, dự đoán 18, residual = 12.

Thêm **6 group z-scores**: amount/risk/velocity theo merchant, risk theo auth, amount theo channel và velocity theo device. Khái niệm gần với `(giá trị−mean_nhóm)/std_nhóm`; các fallback/floor là theo source M, không sao chép cơ chế shrinkage của C68. Tổng cộng **10 AUX columns**, đưa vào hai XGBoost. (Nguồn: M[6,9,11].)

### 4.7. RealMLP và EBM có đường xử lý riêng

**RealMLP:** nhận raw, bốn decimal features, biến day×velocity, category từ floor của biến số, quantile bins, category kết hợp và TE riêng cho bốn cột bằng `TargetEncoder`. Sau đó còn có các transforms của pytabkit như one-hot, median center, robust scale, smooth clip và embedding. Không lấy toàn matrix F03a đưa nguyên sang mạng. (Nguồn: M[6,13].)

**EBM:** nhận 34 cột gồm 13 số + 6 flags + 5 category + 10 digit codes. Không ghép fraud TE. Category/flags là nominal; digit codes trong champion là continuous. Các digit codes đã qua factorize nên không luôn bằng chính giá trị chữ số 49 hay 4. Đây là một chi tiết triển khai phải nói đúng khi giải thích tính diễn giải của EBM. (Nguồn: M[5,15].)

<a id="c68"></a>
## 5. Luồng xử lý của C68

### 5.1. Feature từng dòng: quan hệ, chế độ hoạt động và chữ số

C68 tạo log, tỷ lệ, tích và cờ từ các predictor. Ví dụ: amount/(balance+1), velocity/(txn_count+1), retry×(disputes+1), sin/cos của giờ/ngày và các tương tác với cờ clean. Các cột được tạo để classifier nhìn những quan hệ khác biểu diễn raw. Chúng không tự là kết luận gian lận. (Nguồn: C[8].)

**Clean regime trong C68** đòi hỏi cả sáu flags bằng 0, CVV retry bằng 0 và prior disputes bằng 0. Không dùng định nghĩa chỉ “sáu flags bằng 0” của một thí nghiệm khác thay cho source này.

C68 tách chữ số bằng số nguyên sau khi scale/round. Velocity dùng một chữ số thập phân; **merchant risk dùng hai chữ số**, khác M. Vì vậy cùng một tên trường không đảm bảo hai hệ tạo cùng khóa.

| Với amount = 120,49 | M | C68 |
|---|---|---|
| Chữ số hàng phần mười = 4 | `dig__amount_usd__tenths` | `d1__amount_usd` |
| Giá trị 1204 | `dig__amount_usd__int10x` | `tenths__amount_usd` |

Nguồn: M[5], C[8]. Tên `tenths` ở hai hệ **khác nghĩa**. Khi ghép hoặc thuyết trình phải nhìn công thức thay vì suy theo tên. Tiền tố leading cũng được xây khác: M dùng chuỗi bỏ dấu chấm và số 0 đầu; C68 dùng tiền tố phần nguyên kèm độ dài.

Source C68 ghi nhận **86 dense domain columns, 86 one-dimensional keys và 19 raw pair keys**. Đây là số lượng feature/key, chưa phải số model. (Nguồn: C[8] và output của cell.)

### 5.2. Ridge surprise: lệch khỏi một quan hệ giữa predictor

C68 fit năm Ridge regressors với mục tiêu: velocity, merchant risk, log-amount, log-hours và log-balance. Mỗi regressor nhận bốn mục tiêu quan sát còn lại cùng context số, flags, category one-hot và giờ/ngày. Sau chuẩn hóa, Ridge dùng alpha = 100. Kết quả tạo **5 residual actual−prediction**. (Nguồn: C[8].)

Training residual của khối Ridge này là **in-sample của regressor phụ**; không có crossfit riêng giống AUX của M. Outer query vẫn chỉ áp regressor fit từ outer-fit. Cả hai sự thật cần được trình bày để mô tả đúng phạm vi xử lý.

### 5.3. Group z-score: so giao dịch với nhóm tương ứng

C68 có ba nhóm: merchant, channel×auth và band của số giao dịch 24 giờ; mỗi nhóm dùng năm đại lượng số, tạo **15 cột**. Mean/variance nhóm được làm trơn về global statistics với prior 20 và có floor bảo vệ. (Nguồn: C[8].)

**Ví dụ minh họa:** amount 120,49, mean nhóm sau làm trơn 80, std 40 thì z ≈ **1,01225**. Đây là vị trí tương đối so với nhóm, chưa phải xác suất fraud.

GLM và các residual learners nhận nhóm cột này; hai standalone tree pillars không nhận nó trong source hiện tại. (Nguồn: C[12].)

### 5.4. Atomic windows: nhìn mật độ giá trị gần nhau

C68 đổi sáu biến số thực thành ticks. Với amount, một tick là 0,01; với velocity, một tick là 0,1. Cửa sổ ±2 tick vì vậy tương ứng ±0,02 ở amount và ±0,2 ở velocity. Nó là lân cận theo **giá trị số**, không phải theo thời gian. (Nguồn: C[8].)

Có hai nhánh:

- **18 cột không nhãn:** ba thống kê mỗi trường, so mật độ tại giá trị với cửa sổ gần và mức tần suất. Training loại đóng góp của chính dòng; query dùng count từ reference. Ví dụ minh họa cho một thống kê: `log((count_tại_điểm+alpha)/(count_cửa_sổ_±2/5+alpha))`.
- **6 cột có nhãn:** fraud rate trong cửa sổ ±5 tick, **loại toàn bộ nhóm có đúng giá trị trung tâm**, có làm trơn. Training được tạo bằng inner crossfit; query dùng toàn reference. Đây là supervised neighbor-window TE, khác nhánh count ở trên.

Nguồn: C[8], `compute_inductive_atomic_window_features`. Không được mô tả cả hai nhánh đều “không dùng nhãn”.

### 5.5. TE engine: nhiều cách gom nhóm và làm trơn

C68 dùng sufficient statistics — số dòng và tổng nhãn theo nhóm/block — để tính encoding và trừ các block bị giữ lại. Điều này giảm việc xây lại nhiều map lớn nhưng không đổi yêu cầu giữ đúng nhãn reference. (Nguồn: C[8,12].)

| Nhóm encoding | Số cột theo cấu hình đầy đủ | Cách nhìn |
|---|---:|---|
| 86 khóa một chiều × 3 mức làm trơn | 258 | Cùng khóa nhưng độ tin cậy vào nhóm khác nhau |
| Pair TE | 26 | 19 pair gốc và 7 pair dùng quantile bins |
| Hierarchical TE | 6 | Dùng mức gom nhóm làm prior cho bước tiếp |
| Markov-named TE | 6 | Kết hợp thông tin phần lẻ/phần nguyên theo công thức source |
| Cents pooled TE | 8 | Chia sẻ rồi điều chỉnh theo bốn trường hai chữ số |
| Mod-100 pooled TE | 12 | Chia sẻ rồi điều chỉnh theo sáu trường |

Tổng từ các khối trên là **316 cột TE** trước khi chọn subset. Các mức một chiều là m = 5/20/80, pair m = 20; source còn scale mức làm trơn theo kích thước reference. Nhánh hierarchical có các mức riêng; cents pooled dùng 40/25, mod-100 pooled dùng 60/30. (Nguồn: C[8,12].)

“Markov” là tên khối trong code; nó **không xây một chuỗi giao dịch theo thời gian của từng khách hàng**. Hierarchical ở đây là cơ chế truyền prior giữa các mức khóa; không suy thêm rằng mọi nhóm đều là một cây phân cấp nghiệp vụ hoàn toàn lồng nhau.

Primary GLM dùng training TE qua 5 blocks. GLM phụ dùng 8 blocks, đồng thời đổi C từ 0,0035 sang 0,0040. Query của cả hai dùng cùng `app_probs` được tính trên toàn reference. Vì vậy khác biệt không chỉ là đổi số fold và cũng không phải hai mô hình fraud có hai bộ dữ liệu gốc riêng. (Nguồn: C[12].)

### 5.6. Count, quantile và dense design

C68 tạo log-frequency cho 86 khóa; training có trừ chính dòng. Sáu cột được chia theo tối đa 16 quantile bins từ 17 mốc, rồi tạo thêm bảy pair keys. Vocabulary, count và bin boundaries được học từ reference của bundle; query chỉ tra/áp map đó. (Nguồn: C[12].)

Dense design cho GLM ghép một số domain columns, 5 surprise, 18 atomic không nhãn, logit của 6 atomic có nhãn, 15 group z-scores, one-hot cho các biến ít mức và hai kiểu spline trên sáu biến số. Hai kiểu spline dùng uniform knots và quantile knots để biểu diễn đường cong khác nhau. TE probabilities được đổi logit rồi ghép với dense design và chuẩn hóa từ fit. (Nguồn: C[10,12].)

### 5.7. Các matrix cuối và cách biểu diễn category

Tên matrix là khóa để đọc đúng source:

| Matrix | Nội dung chính | Có group z-score? | Có fraud TE trực tiếp? |
|---|---|---|---|
| `zt_stand` | Domain, surprise, atomic không nhãn, category, log-frequency | Không | Không |
| `X_zt` | `zt_stand` + group z-score | Có | Không |
| `X_pr` | `X_zt` + atomic có nhãn + TE được chọn | Có | Có |
| `X_pr_stand` | `zt_stand` + atomic có nhãn + TE được chọn | Không | Có |

Pruned TE giữ các cột một chiều m = 20/80, bỏ m = 5 và bỏ khối pair TE phẳng, đồng thời giữ các khối hierarchical/Markov/pool. Đây là cách chọn cột định sẵn trong source. (Nguồn: C[12], `pruned_idx`.)

LightGBM giữ DataFrame category. Residual XGBoost bật native categorical. **Hai CatBoost và TabM nhận matrix số với category đã đổi `.cat.codes`**, không truyền `cat_features` vào các CatBoost classifier này. Như vậy cùng bảng nghiệp vụ nhưng cách biểu diễn category còn tùy learner. (Nguồn: C[12], `_to_cb_float32`.)

TabM còn StandardScaler trên matrix của nó và clip đầu vào về [−10, 10]. Đó là bước riêng của neural learner, không phải mọi pillar C68 đều được scale như TabM. (Nguồn: C[10].)

<a id="routing"></a>
## 6. Tra nhanh: mỗi mô hình nhận gì?

| M | Matrix/nhóm feature | Có GLM offset? |
|---|---|---|
| F01e GLM | Spline, one-hot, số/flags, TE/gen, count, hinge; không AUX | Không |
| F02e residual XGB | Raw, mã category/digit, TE/gen đã bỏ `te__j`, AUX; không KCNT | Có |
| F03a standalone XGB | Raw, mã category, toàn TE/gen, AUX, KCNT | Không |
| F04c RealMLP | DataFrame và preprocessing riêng ở mục 4.7 | Không |
| F03b EBM | 34 cột raw/category/flags/digit codes | Không |

Nguồn: M[6,9,11,13,15]. F01e hỗ trợ F02e; chỉ bốn prediction F02e/F03a/RealMLP/EBM vào `CORE4`.

| C68 | Matrix/nhóm feature | Có GLM offset? |
|---|---|---|
| `enh_dense_glm` | Full TE logit + dense design, training TE 5-block | Không |
| `glm_8block_c004` | Full TE logit + dense design, training TE 8-block | Không |
| `enh_prunedte_res_cb` | `X_pr` đổi matrix số | Có |
| `enh_prunedte_res_lgb` | `X_pr` DataFrame | Có |
| `cal_zerote_res_xgb` | `X_zt` | Có |
| `stand_lgb_ms` | `X_pr_stand` DataFrame | Không |
| `stand_cb_ms` | `X_pr_stand` đổi matrix số | Không |
| `enh_res_tabm16` | `X_pr` đổi matrix số, scaler/clip riêng | Có |

Nguồn: C[10,12]. `X_zt` không có fraud TE trực tiếp, nhưng teacher GLM của nó vẫn được học từ nhãn và TE. “Zero-TE” không làm cả pipeline trở thành không phụ thuộc encoding nhãn.

<a id="folds"></a>
## 7. Fold, nhãn và những giới hạn phải kể đúng

Luồng mong muốn khi xét một outer fold:

```text
Train gốc
  ├─ Outer-fit: học map, tạo inner-crossfit features, fit model
  └─ Outer-validation: chỉ áp map/model từ outer-fit → lưu prediction

Lặp các outer folds → ghép theo ID → OOF
Test: áp các fit tương ứng; không có nhãn để tính AUC
```

M legacy dùng 10 outer folds; C68 legacy dùng 5 outer folds. Không lấy hai AUC đó trừ nhau rồi quy toàn bộ chênh lệch cho kiến trúc.

Các điểm cần nói rõ khi giải thích chất lượng kiểm định:

1. **M inner early-stopping:** fraud TE được tạo trước khi tách ES holdout. Nhãn ES có thể ảnh hưởng features của ES-training; giữ riêng điều này với outer-held vẫn nằm ngoài base fitting.
2. **C68 GLM offset crossfit:** dense design đã được dựng, trong đó có supervised atomic features, trước một số inner fits tạo offset. Không tuyên bố mọi tầng feature đều được dựng lại độc lập trong từng inner split.
3. **C68 residual XGB/TabM:** training dùng margin `z_cf_cal` đã hiệu chỉnh; query cộng margin GLM gốc theo source. Hai phía chưa dùng đúng cùng phép hiệu chỉnh margin.
4. **Meta của source M/C68:** dùng lại global base OOF. Meta-fold held-out có thể đã gián tiếp góp nhãn vào quá trình tạo một số base predictions ở meta-training. Do đó metric metaCV này không phải kiểm định fully nested toàn bộ recipe.

Nguồn: M[6,9,17], C[12,18]; [reports/64](../64_Best_Version_Reanalysis_20261210.txt), [reports/70](../70_ML_Reports_Critical_Review_20261211.md). Đây là mô tả giới hạn của source đã có, không phải thay đổi mã trong lượt tài liệu.

**Cập nhật 12/12/2026:** [NB44 outer fold 0 đã hoàn tất](../71_NB44_Outer0_Results_20261212.txt), có paired predictions C68/M trên 139.992 held-out ID, đạt 20% coverage. Chưa hoàn tất toàn bộ 5 outer folds. Trạng thái này thay cho mô tả cũ rằng còn thiếu M query ở outer fold 0.

<a id="export"></a>
## 8. Từ feature đến file cuối: kiểm soát ID và thang điểm

Các bước preprocessing bên trên không làm M/C68 thành một tập cột có thể ghép tùy ý. Mỗi recipe tạo prediction riêng; NB37 nhận CSV C68 đã có, huấn luyện M rồi ghép **prediction theo ID**. (Nguồn: NB37 cells 2, 6, 8.)

Trước một phép ghép cần kiểm tra: ID không thiếu và không trùng; hai phía có cùng tập ID; sắp về đúng thứ tự; cột prediction đúng nghĩa và cùng thang. Phân biệt probability trong [0,1] với logit có thể âm/dương. Trong NB37, blend ngoài dùng logit và epsilon = 1e-12.

Các phép phối diễn ra ở vị trí khác nhau:

- M-test phối kết quả CV và full refit theo 50/50 trên logit, sau các bước meta của M.
- C68-test phối 70% full refit và 30% fold-average trên logit **ở từng pillar**, trước Platt và residual stacker.
- NB37 mới phối hai đầu ra hoàn chỉnh M và C68 theo công thức ngoài.

Nguồn: M[17,19], C[20,22], NB37 cell 8. Không hoán đổi vị trí các phép phối, vì các bước biến đổi/fit phía sau có thể phi tuyến.

File xuất cuối phải có đúng `id,is_fraud`, prediction hữu hạn trong [0,1], đủ tập ID và thứ tự của sample. Đọc lại CSV là bước kiểm tra file thật, khác việc chỉ nhìn DataFrame trước khi ghi. Lượt tài liệu này không tạo submission mới.

<a id="pitfalls"></a>
## 9. Những câu dễ nói sai và cách diễn đạt chính xác

| Dễ hiểu nhầm | Cách nói theo source |
|---|---|
| “Hai hệ cùng feature vì cùng CSV” | Cùng dữ liệu gốc nhưng khác feature engineering, precision và routing |
| “Mọi cột mới đều dùng nhãn” | Có feature từng dòng, thống kê không nhãn và thống kê có nhãn |
| “Target encoding chỉ là group mean trên toàn train” | Có smoothing và crossfit; validation/test tra map từ fit |
| “Tenths ở M/C68 là một thứ” | M có khóa chữ số phần mười; khóa tên tenths của C68 là scaled-value chia 10 |
| “Zero-TE là không phụ thuộc TE ở mọi tầng” | Matrix cây không có direct TE; offset GLM vẫn phụ thuộc nhãn/TE |
| “C68 là mô hình chuỗi vì có Markov” | Khối tên Markov tạo encoding số; không dựng lịch sử theo khách hàng |
| “CatBoost tự xử lý category ở đây” | Source C68 đã đổi category sang numeric codes trước CatBoost |
| “Đã có đủ OOF kiểm toàn recipe” | NB44 hiện mới xong một outer fold; source metaCV có phạm vi riêng |

<a id="talk"></a>
## 10. Đoạn giải thích có thể dùng khi thuyết trình

“Chúng tôi bắt đầu từ 24 thuộc tính giao dịch. Từ một thuộc tính như số tiền, hệ thống có thể giữ giá trị gốc, tạo thang log, tách chữ số và đo mức khác thường so với nhóm. Với các thống kê liên quan nhãn, training cần crossfit để hạn chế việc một dòng tự mang đáp án vào feature. Các nhóm mô hình nhận những bộ feature được thiết kế riêng, tạo prediction rồi mới ensemble.”

“M nổi bật ở GLM làm nền cho XGBoost, các encoding chữ số, hai nhánh cây khác cách học, RealMLP và EBM. C68 mở rộng theo hướng một nền GLM giàu thống kê: có các lân cận giá trị, Ridge surprise, group z-score, nhiều kiểu encoding và các learner hiệu chỉnh quanh nền. Cần phân biệt độ phong phú của feature với số phiếu độc lập ở tầng phối.”

Khi bị hỏi “một giao dịch cụ thể đi qua đâu?”, chọn T và kể theo thứ tự: **giá trị gốc → feature từng dòng → tra thống kê từ reference → matrix của learner → prediction → phối**. Chỉ đưa ra số đóng góp thật của từng feature khi đã có fitted model và công cụ giải thích phù hợp.

<a id="checks"></a>
## 11. Phạm vi và kiểm chứng

Đây là tài liệu mô tả source/metrics, không phải một thí nghiệm mới. Không fit model, không chạy source huấn luyện và không submit. Mọi ví dụ số đều giả định; các phép tính được kiểm bằng Python toán học thuần.

Các bằng chứng: [source_facts.json](./_audit/deepdive_20261212/source_facts.json) ghi kiểm tra source và phép tính; [document_verification.json](./_audit/deepdive_20261212/document_verification.json) ghi kiểm tra tài liệu, đường dẫn và tính ổn định của nguồn. Bản này không sửa notebook, CSV hoặc tài liệu gốc.
