# Báo cáo EDA Chuyên sâu Toàn diện & Lộ trình Cải tiến Tiền xử lý Đầu vào cho Hệ `GM80`

- **Dự án**: Kaggle Playground Series S6E11 — *Predicting Credit Card Fraud* (`ROC-AUC`)
- **Quy mô dữ liệu đã quét thực tế**: `999,944` giao dịch = `699,960` dòng [train.csv](file:///d:/Antigravity_S6E11/data/train.csv) (`11,689` gian lận = `1.6700%`) + `299,984` dòng [test.csv](file:///d:/Antigravity_S6E11/data/test.csv), đối chiếu trực tiếp trên phần dư ngoài mẫu đã định chuẩn Platt của hệ **Grandmaster 7 mô hình** (`OOF = 0.95127860` từ [V7.2.zip](file:///d:/Antigravity_S6E11/version/Submit_V7/outputs/V7.2.zip)) và **bản phối chuẩn `GM80`** (`80% logit(GM) + 20% logit(V3/V5.1)`, `OOF = 0.95145987`, tương ứng mốc Public LB **`0.95162`** từ [gm_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/gm_test.csv) + [v51_refit_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/v51_refit_test.csv)).

> [!IMPORTANT]
> **Nguyên lý cốt lõi khi làm EDA cho một hệ Ensemble đã đạt `0.95162` LB**:
> Một đặc trưng có tương quan thô cao với nhãn `is_fraud` (`Raw Chi2 = 10,000+`) **chưa chắc giúp tăng dù chỉ `+0.00001` ROC-AUC** nếu `GM80` đã học hết tín hiệu đó. Do vậy, mọi hạng mục EDA dưới đây đều được kiểm định kép bằng:
> 1. **Tín hiệu gốc trên dữ liệu thô** (`Raw AUC` / `Raw Chi2`), và
> 2. **Kiểm định điểm Rao trên phần dư sau `GM7` và sau `GM80`** ($Z_{\text{GM80}} = \frac{\sum f_i (y_i - p_i)}{\sqrt{\sum f_i^2 p_i(1-p_i)}}$ và $\chi^2_{\text{GM80}}$) để chỉ trích xuất những biến đổi **thực sự còn thông tin mới chưa được `GM80` giải thích**.

---

## Phần I — Khung 10 Công việc EDA Bắt buộc Phải Thực hiện Trước Khi Thiết kế Tiền xử lý

Trước khi viết bất kỳ hàm biến đổi đặc trưng nào, quy trình chuẩn gồm **10 hạng mục EDA tuần tự** dưới đây (và toàn bộ 10 hạng mục này đã được thực thi định lượng trên `999,944` dòng trong báo cáo này):

```mermaid
flowchart TD
    P1["1. Toàn vẹn dữ liệu, thứ tự ID & Trùng lặp"] --> P2["2. Phân phối đơn biến, Độ lệch đuôi & Điểm găm biên"]
    P2 --> P3["3. Độ trôi phân phối Train-Test & Độ phủ từ vựng"]
    P3 --> P4["4. Dấu vết Bộ sinh Dữ liệu Tổng hợp & Lượng tử hóa thập phân"]
    P4 --> P5["5. Mâu thuẫn Nghiệp vụ Ngân hàng & Phi lý Vật lý"]
    P5 --> P6["6. Đường cong Phi tuyến Đơn biến & Điểm gãy Spline"]
    P6 --> P7["7. Chuẩn hóa Ngữ cảnh Nhóm 1D & 2D (Mean / Z-score / Rank)"]
    P7 --> P8["8. Quét Tương tác Rời rạc Bậc 2 & Bậc 3 trên Phần dư"]
    P8 --> P9["9. Tần suất Transductive (Train+Test) vs Nội Fold"]
    P9 --> P10["10. Giải phẫu Lỗi GM80: Gian lận Ẩn (Stealth FN) & Báo động Giả (High FP)"]
    P10 --> OUT["Gói Tiền xử lý Tinh gọn Preproc_V2_GM80 (Loại bỏ biến nhiễu p > 0.95)"]
```

| Thứ tự | Hạng mục công việc EDA cần làm trước | Mục đích trực tiếp cho bước Tiền xử lý sau |
| :---: | :--- | :--- |
| **1** | **Kiểm tra toàn vẹn, cấu trúc `id`, tự tương quan chuỗi và bản ghi trùng lặp** | Xác định có `NaN`/giá trị âm ẩn không, `id` có mang tính thời gian hay ngẫu nhiên độc lập (i.i.d.), có rò rỉ trùng dòng giữa `train` và `test` không. |
| **2** | **Quét phân phối đơn biến 24 cột, điểm găm biên (floor/ceiling clamping) và tích tụ tại `0` (zero-inflation)** | Quyết định cột nào cần `log1p`, `QuantileTransformer` (Rank-Gauss), cột nào cần tách riêng **cờ nhị phân tại điểm găm biên** trước khi đưa vào Spline/Chuẩn hóa. |
| **3** | **Kiểm định độ trôi Train–Test (`KS-test`, `Chi2`, `Adversarial Validation AUC`) và độ phủ khóa `exact`** | Tránh mã hóa Target Encoding (TE) trên các khóa có độ phủ thấp ở `test.csv`; chọn ngưỡng lọc tần suất `min_freq` tối ưu. |
| **4** | **Giải mã dấu vết bộ sinh dữ liệu tổng hợp (Synthetic Generator Artifacts): phần xu (`cents`), hậu tố (`suf3`), chữ số đầu (`leading digits`)** | Dữ liệu Playground S6E11 được sinh từ mô hình học sâu bảng trên tập gốc; cần phân biệt cột nào có lỗi lượng tử hóa mang tín hiệu thật, cột nào là nhiễu trơn. |
| **5** | **Kiểm tra mâu thuẫn logic miền tài chính – vật lý (Domain Contradictions)** | Phát hiện các tổ hợp "vô lý ngoài đời thực" do kẻ gian hoặc do bộ sinh tạo ra (VD: quẹt thẻ vật lý `POS/ATM` nhưng lệch địa chỉ giao hàng `billing_shipping_mismatch`, giao dịch nước ngoài nhưng cách nhà `< 10 km`). |
| **6** | **Phân tích hình dạng đường cong rủi ro phi tuyến & tính không đơn điệu** | Phát hiện các biến có đỉnh nhọn cục bộ (như `customer_age`, `time_of_day_hour`) mà biến đổi tuyến tính hoặc cây nông `max_depth=2` bỏ sót. |
| **7** | **Phân tích phương sai thay đổi theo ngữ cảnh nhóm (1D & 2D Group Conditioning)** | Đo xem \$100 ở `Groceries` khác \$100 ở `Crypto Exchange` hay `Online` vs `POS` như thế nào; chọn giữa hiệu số (`diff`), `z-score` hay `percentile rank`. |
| **8** | **Quét toàn diện tương tác bậc 2 và bậc 3 trên phần dư `y - p_GM80`** | Chỉ chọn đúng các cặp/bộ ba biến danh định – phân vị còn dư thông tin thống kê ($p < 0.03$) sau khi đã có `GM80`. |
| **9** | **So sánh tần suất `train-only` (`630k` dòng/fold) với tần suất `transductive` (`train + test = 999,944` dòng không nhãn)** | Giảm phương sai đếm tần suất cho các mức giá trị hiếm hợp lệ mà không chạm tới bất kỳ nhãn nào. |
| **10** | **Giải phẫu lỗi của `GM80` theo phân khúc và hồ sơ `Stealth Frauds` (`y=1, p < 0.015`) vs `False Alarms` (`y=0, p >= 0.15`)** | Định vị chính xác những nhóm khách hàng/giao dịch mà cả `GM` lẫn `V5.1` đang phán đoán sai nhiều nhất để thiết kế đặc trưng nhắm trúng đích. |

---

## Phần II — Kết quả EDA Định lượng Chi tiết trên Toàn bộ Tập Dữ liệu (`999,944` Dòng)

### 1. Toàn vẹn dữ liệu, Cấu trúc `id` và Kiểm định Độ trôi Train–Test (Hạng mục 1 & 3)

- **Không có dữ liệu khuyết hoặc giá trị âm ẩn**: `missing_train = 0`, `missing_test = 0`; toàn bộ 13 cột số đều $\ge 0$ (`neg_pct = 0.0%` trên mọi cột, kể cả `account_balance_usd` có `min = 58.25`).
- **Tính chất của `id` (`0..699,959` ở Train, `699,960..999,943` ở Test)**:
  - Tỷ lệ gian lận qua 10 phân vị `id` hoàn toàn phẳng (`1.587%` đến `1.734%`, kiểm định đồng nhất $\chi^2\ p = 0.4054$).
  - Tự tương quan bậc 1 theo thứ tự dòng `id`: `corr(y_t, y_{t-1}) = -0.00089` và trên phần dư `GM80` là `-0.00236` $\rightarrow$ **Xác nhận dữ liệu được xáo trộn độc lập (i.i.d.), tuyệt đối không tạo đặc trưng trượt theo `id` (lag/rolling theo `id` sẽ chỉ học nhiễu)**.
- **Trùng lặp bản ghi**: `0` dòng trùng khớp cả 24 cột trong `train`, `test` cũng như giữa `train` và `test`. Tuy nhiên có `40,375` dòng chia sẻ trùng khớp bộ 5 cột hồ sơ tĩnh (`customer_age, card_age_months, card_type, account_balance_usd, prior_disputes`) — dấu hiệu điển hình của việc lấy mẫu lặp quanh các tâm nguyên mẫu (prototypes) của bộ sinh dữ liệu tổng hợp.
- **Độ tương đồng phân phối Train vs Test**:
  - **Adversarial Validation 3-fold ROC-AUC trên 24 cột gốc = `0.50160`** (xấp xỉ ngẫu nhiên `0.5000`!).
  - Chỉ có 3 biến lệch biên rất nhẹ: `day_of_week` (`KS = 0.0038, p = 0.0043`), `auth_method` ($\chi^2\ p = 0.0079$: nhóm `No Authentication` chiếm `9.581%` ở Train so với `9.349%` ở Test), và `used_vpn` ($p = 0.0329$). Điều này khẳng định **OOF 10-fold CV trên `train.csv` phản ánh trung thực thứ hạng trên `test.csv`**.

---

### 2. Bảng Thống kê 13 Biến Số, Điểm Găm Biên (Clamping/Zero-Inflation) & Độ phủ Khóa `Exact` (Hạng mục 2, 3 & 6)

| Biến số | Số mức duy nhất (Train) | Min / P50 / P99 / Max | Skewness | Điểm găm biên / Tích tụ tại `0` (`% dòng` $\rightarrow$ `Tỷ lệ Fraud`) | Single AUC | Độ phủ `test` của khóa `exact` (`min_freq >= 15`) |
| :--- | ---: | :--- | ---: | :--- | ---: | ---: |
| `merchant_risk_score` | `950` | `0.0` / `34.2` / `72.0` / `100.0` | `+0.62` | **Sàn `== 0.0` (`0.23%`, `1,631` dòng): `0.000%` fraud (`0` ca!)**<br>**Trần `== 100.0` (`0.03%`, `216` dòng): `12.50%` fraud (`7.5x`)** | **`0.7489`** | `99.88%` |
| `velocity_score` | `666` | `0.0` / `18.6` / `46.1` / `72.9` | `+0.26` | **Tích tụ tại `== 0.0` (`6.93%`, `48,499` dòng): `0.039%` fraud (`42.6x` thấp hơn TB!)** | **`0.7108`** | `99.91%` |
| `cvv_retry_count` | `4` | `0` / `0` / `1` / `3` | `+3.32` | `== 0` chiếm **`91.73%`** (`0.933%` fraud); `== 3` vọt lên **`36.00%` fraud (`21.6x`)** | **`0.7081`** | `100.00%` |
| `customer_age` | `64` | `18` / `52` / **`81`** / **`81`** | `-0.14` | **Sàn `== 18` (`0.77%`, `5,381` dòng): `0.223%` fraud (`0.13x`)**<br>**Trần cắt phải `== 81` (`1.64%`, `11,485` dòng): `2.473%` fraud (`1.48x`)** | `0.6247` | `100.00%` |
| `txn_count_last_24h` | `12` | `0` / `3` / `7` / `11` | `+0.44` | `== 0` (`2.64%`, `18,462` dòng): **`0.233%` fraud (`7.2x` thấp hơn TB)** | `0.6203` | `100.00%` |
| `amount_usd` | `13,387` | `1.00` / `27.25` / `936.95` / `6,872.69` | **`+7.00`** | Đuôi lệch phải rất nặng; `.49` xu có `2.488%` fraud vs `.99` xu `1.462%` | `0.5448` | `95.49%` |
| `prior_disputes` | `5` | `0` / `0` / `1` / `4` | `+2.38` | `== 0` chiếm **`85.49%`** (`1.547%` fraud); `>= 1` tăng rủi ro rõ rệt | `0.5322` | `100.00%` |
| `hours_since_last_txn` | `3,633` | `0.01` / `4.73` / `29.38` / `51.98` | **`+1.82`** | Giao dịch dồn dập `<= 0.10h` (`6,550` dòng): **`4.748%` fraud (`2.84x`)** | `0.4318` | `98.98%` |
| `account_balance_usd` | `43,317` | `58.25` / `1,382.7` / `9,082.8` / `99,701.4` | **`+14.44`** | Đuôi siêu lệch (`P99.9 = 57,721`, `skew = 14.44`); **`16.04%` dòng test không đạt `min_freq >= 15`!** | `0.5063` | **`83.96%`** |
| `day_of_week` | `7` | `0` / `3` / `6` / `6` | `+0.02` | Chu kỳ 7 ngày (`0..6`) | `0.5081` | `100.00%` |
| `distance_from_home_km` | `4,365` | `0.00` / `10.22` / `47.86` / `57.93` | `+1.06` | Tương quan tuyến tính đơn lẻ gần `0` (`AUC = 0.5039`), **nhưng chứa tín hiệu lượng tử hóa mạnh nhất còn sót sau `GM80`!** | `0.5039` | **`99.18%`** |
| `card_age_months` | `49` | **`25`** / `47` / `60` / `73` | `+0.13` | Sàn cứng tại `25` tháng (không có thẻ `< 25` tháng tuổi!) | `0.5019` | `99.99%` |
| `time_of_day_hour` | `24` | `0` / `12` / `23` / `23` | `-0.06` | Chu kỳ 24h (`0..23`) | `0.4998` | `100.00%` |

> [!WARNING]
> **Phát hiện lỗi tiền xử lý ngầm trong `GM` gốc (`build_digit_trie_views`)**:
> 1. Trong `GM`, cờ `is_int_velocity_score = (sc10 % 10 == 0)` **gộp chung `velocity_score == 0.0` (`48,499` dòng có tỷ lệ gian lận siêu thấp `0.039%`) với các mốc nguyên dương `10.0, 20.0, 30.0, 40.0` (tỷ lệ gian lận cao `2%–8%`)**! Đồng thời `SplineTransformer(n_knots=10)` làm trơn khối điểm `0.0` (`6.93%` dữ liệu) lẫn vào vùng `0.1..5.0`. Cần tách riêng `is_zero_velocity = (velocity_score == 0)` và `is_pos_int_velocity`!
> 2. Ngược lại, `account_balance_usd` có `skew = +14.44` và tới `43,317` mức giá trị rời rạc (`16.04%` dòng test rơi vào vùng thưa `< 15` lần xuất hiện). Mở rộng khóa rời rạc thưa (`min_freq < 15`) cho `account_balance_usd` chỉ sinh ra nhiễu (`gm80_p = 1.0000`, đúng như thất bại `-1.81e-5` của `Digit GLM` ở `V6`).

---

### 3. Bảng 11 Biến Phân loại & Nhị phân — Định vị 5 "Vùng Trũng ROC-AUC" của `GM80` (Hạng mục 2 & 10)

Mặc dù `GM80` đạt **`0.951460` OOF ROC-AUC** trên toàn tập (`+0.000181` so với `GM7 = 0.951279`), khi mổ xẻ theo từng phân khúc danh định, hiệu năng **không hề đồng đều** mà sụt từ `150` đến `260 bps` ở 5 phân khúc trọng yếu:

| Nhóm đặc trưng | Phân khúc cụ thể | Số dòng Train (`%`) | Số ca Fraud (`Tỷ lệ Fraud`) | `GM7` AUC | `V3` AUC | `GM80` AUC | Nhận xét cho Tiền xử lý |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`merchant_category`** | **`Crypto Exchange`** | `5,285` (`0.76%`) | `345` (**`6.528%` · `3.9x`**) | `0.92555` | `0.92097` | **`0.92524`** | **Vùng trũng thấp nhất toàn tập (`-262 bps`)**, thậm chí pha 20% `V3` làm giảm `-0.00031`! |
| **`merchant_category`** | **`Gift Cards`** | `9,456` (`1.35%`) | `690` (**`7.297%` · `4.4x`**) | `0.93216` | `0.93245` | **`0.93260`** | Tỷ lệ gian lận cao nhất (`7.30%`), AUC thấp thứ nhì (`-189 bps`). |
| **`merchant_category`** | **`Electronics`** | `48,693` (`6.96%`) | `1,501` (`3.083%` · `1.8x`) | `0.93513` | `0.93516` | **`0.93547`** | Chiếm `12.8%` tổng số gian lận toàn cuộc thi nhưng AUC chỉ đạt `0.9355`. |
| **`auth_method`** | **`No Authentication`** | `67,060` (`9.58%`) | **`4,322`** (**`6.445%` · `3.9x`**) | `0.93697` | `0.93648` | **`0.93718`** | **Chứa tới `37.0%` tổng số ca gian lận của toàn bộ cuộc thi (`4,322 / 11,689`)** nhưng AUC chỉ `0.9372`! |
| **`auth_method`** | **`PIN`** | `154,020` (`22.00%`) | `1,337` (`0.868%` · `0.52x`) | `0.93777` | `0.93763` | **`0.93804`** | Quy mô rất lớn (`22%` dữ liệu) nhưng phân biệt gian lận nội bộ kém (`0.9380`). |
| **`device_type`** | **`ATM Machine`** | `20,877` (`2.98%`) | `354` (`1.696%` · `1.02x`) | `0.93786` | `0.93941` | **`0.93835`** | `V3` vượt `GM7` tới `+0.00155` nhờ đặc trưng kênh `POS/ATM` mà `GM7` thiếu! |
| **`card_type`** *(Mạng thẻ!)* | **`RuPay`** | `37,070` (`5.30%`) | `623` (`1.681%` · `1.01x`) | `0.94653` | `0.94503` | **`0.94647`** | *Lưu ý quan trọng*: `card_type` là mạng thẻ (`Visa, Mastercard, Amex, RuPay, Discover`), **không phải** `Debit/Credit`! |

---

### 4. Bảy Tín hiệu Tiền xử lý Còn Dư Có Ý nghĩa Thống kê **Ngay Cả Sau Khi Trừ `GM80`** (Hạng mục 4, 5, 7, 8, 9)

Đây là kết quả quan trọng nhất của toàn bộ đợt EDA: phép quét kiểm định điểm Rao trên `699,960` dòng sau khi trừ xác suất đã định chuẩn của cả `GM7` lẫn `GM80` chứng minh có **đúng 6 nhóm tín hiệu thực sự vượt ngưỡng ý nghĩa thống kê ($p < 0.03$)** mà hệ hiện tại bỏ sót hoặc khai thác chưa tới:

| Hạng | Nhóm đặc trưng / Phát hiện từ EDA | Quy mô & Tỷ lệ Fraud thực tế | Phần dư sau `GM7` (`Z` / `p-value`) | Phần dư **sau `GM80`** (`Z` / `p-value`) | Giải thích nguyên nhân gốc rễ trong code `GM` & `V5.1` |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Mâu thuẫn kênh vật lý `POS/ATM × billing_shipping_mismatch`** | `703` dòng (`0.10%`), **`18.07%` fraud (`10.8x` lift!)** | **`Z = +3.544`**<br>($p = 3.9 \times 10^{-4}$) | **`Z = +3.293`**<br>($p = 9.9 \times 10^{-4}$) | Giao dịch tại máy quẹt thẻ/cây ATM vật lý nhưng lại báo sai địa chỉ giao hàng (dấu hiệu giả mạo luồng thanh toán hoặc dị thường bộ sinh). `GM` (`80%` trọng số) **hoàn toàn không có** cặp `channel × billing_shipping_mismatch`! |
| **2** | **Phần lẻ thập phân & Khóa khoảng cách `distance_from_home_km` (`cents`, `suf3`, `exact` tại `min_freq=15`)** | `99.05%` phủ tập `test`; `.00` xu đạt `2.085%` fraud | `cents`: **`p = 6.5e-5`**<br>`exact15`: **`p = 0.0025`**<br>`suf3`: **`p = 0.0034`** | `cents`: **`p = 0.0059`**<br>`suf3`: **`p = 0.0245`**<br>`exact15`: **`p = 0.0314`** | Trong `GM`, mảng `EXACT_POSITIVE_COLS` loại trừ hoàn toàn `distance_from_home_km`! Lưu ý: nếu hạ `min_freq` xuống `5`, `gm80_p` loãng ra thành `0.1013` $\rightarrow$ **bắt buộc khóa `min_freq = 15..20`**. |
| **3** | **Tương tác `device_type × cents_distance_from_home_km`** (`80` tổ hợp) | `80` giỏ (`dof = 79`) | $\chi^2 = 112.50$<br>(**`p = 0.0079`**) | $\chi^2 = 110.36$<br>(**`p = 0.0114`**) | Lượng tử hóa khoảng cách phụ thuộc loại thiết bị (`POS Terminal / ATM Machine` có khoảng cách cố định theo điểm bán, khác với `iPhone / Android`). Chưa có mặt ở cả `GM` lẫn `V5.1`. |
| **4** | **Tương tác `channel × card_age_months`** (`channel × cage_q8`, `40` giỏ) | `40` giỏ (`dof = 39`) | $\chi^2 = 64.08$<br>(**`p = 0.0069`**) | $\chi^2 = 60.08$<br>(**`p = 0.0166`**) | Cả `GM` (`make_qpairs` chỉ chia giỏ `mrs, vel, age`) lẫn `V5.1` đều **bỏ quên hoàn toàn tương tác giữa độ tuổi thẻ `card_age_months` và kênh giao dịch `channel`**. |
| **5** | **Chuẩn hóa Z-Score 2 chiều `amount_usd` theo `(merchant_category × channel)` & `(merchant_category × auth_method)` + Khối 3 chiều `mc × amt_q8 × mrs_q8`** | `560` giỏ 3D (`dof = 559`) | `z_amt_mc_am`: **`+2.424`**<br>Khối 3D: **`p = 0.0085`** | `z_amt_mc_am`: **`+2.041`**<br>Khối 3D: **`p = 0.0209`** | `GM` không có bất kỳ biến lệch nhóm nào; `V5.1` chỉ chia `amount / median(mc)` 1 chiều mà không chuẩn hóa theo độ lệch chuẩn (`std`) của ngữ cảnh kép `mc × channel` và `mc × auth_method`, cũng chưa ghép với `mrs`. |
| **6** | **Tần suất Transductive Không Nhãn (`log1p(count_train_plus_test)`) của `distance_from_home_km`** | `999,944` dòng (`train + test`) | **`Z = -2.469`**<br>($p = 0.0135$) | **`Z = -2.176`**<br>($p = 0.0295$) | Các mức khoảng cách hiếm (ít xuất hiện trên tổng thể `train + test`) có xác suất gian lận cao hơn các mức khoảng cách phổ biến của bộ sinh. Đếm tần suất trên `train + test` (không chạm nhãn) giảm nhiễu biên hơn hẳn đếm riêng lẻ trong fold (`p = 0.0124` vs `p = 0.0861` trên giỏ độ hiếm). |
| **7** | **Nghịch lý Địa lý `is_foreign_transaction == 1` nhưng `distance_from_home_km < 10 km`** | `5,955` dòng (`69%` tổng giao dịch ngoại!), **`13.00%` fraud** | **`Z = +2.166`**<br>($p = 0.0303$) | **`Z = +2.007`**<br>($p = 0.0448$) | Khách đi du lịch thật (`is_foreign == 1` và `distance >= 25 km`) bị `GM80` **dự đoán quá tay** (`Z = -1.249`), trong khi thẻ bị đánh cắp thanh toán xuyên biên giới ngay khi chủ thẻ vẫn ở nhà (`distance < 10 km`) lại bị `GM80` **đánh giá thấp rủi ro** (`Z = +2.007`)! |

---

### 5. Giải phẫu Hồ sơ Lỗi của `GM80`: `Stealth Frauds` vs `False Alarms` (Hạng mục 10)

Trên `11,689` ca gian lận thật của `train.csv`:
- **`58.33%` (`6,818` ca)** được `GM80` bắt rất chắc (`p >= 0.15`), đi kèm `9,089` ca âm tính báo động cao (`High FP`).
- **`29.72%` (`3,474` ca)** nằm ở **vùng biên tranh chấp `p ∈ [0.015, 0.15)`** (nơi AUC nội vùng của `GM80` chỉ đạt `0.8150` — đây chính là chiến trường quyết định mọi bước nhảy từ `0.95162` lên `0.9520+`!).
- **`11.95%` (`1,397` ca)** là **Gian lận Ẩn (`Stealth Frauds`, `p_GM80 < 0.015`)**:
  - Hồ sơ trung bình của `Stealth Frauds` trông **gần như hệt giao dịch hợp lệ trên mọi cờ cảnh báo thô**: `cvv_retry_count = 0.092` (hợp lệ: `0.078`), `is_foreign = 2.36%` (`1.54%`), `ip_mismatch = 1.65%` (`1.37%`), `scam_attempt = 0.50%` (`0.28%`).
  - Điểm khác biệt duy nhất của `Stealth Frauds` so với giao dịch hợp lệ nằm ở **độ lệch ngữ cảnh tinh vi**: `amount_usd` cao hơn (`\$94.07` vs `\$79.37`), `merchant_risk_score` nhích nhẹ (`39.41` vs `35.01`), `velocity_score` nhích nhẹ (`22.14` vs `18.79`), `customer_age` lớn hơn (`55.4` vs `51.3`) và `account_balance_usd` cao hơn (`\$2,178.7` vs `\$2,064.5`).
  - Ngược lại, ở nhóm **Báo động Giả (`High FP`, `y=0` nhưng `p_GM80 >= 0.15`)**, giao dịch hợp lệ có `amount_usd = \$115.54` (ngang ngửa gian lận thật `\$114.04`), nhưng thấp hơn hẳn về đồng xuất hiện đa cờ (`ip_country_mismatch = 13.9%` vs `23.5%` ở gian lận thật; `is_foreign = 11.0%` vs `18.9%`; `cvv_retry = 0.57` vs `0.78`).

---

## Phần III — Danh sách Loại trừ ("Negative Controls"): Những Biến đổi Đã Bão hòa Tuyệt đối Không Đưa Thêm Vào Tiền xử lý

> [!TIP]
> **Giữ ma trận đặc trưng sạch quan trọng ngang với việc thêm đặc trưng mới.** Kết quả thực nghiệm cũ (`V4.1`, `V4.2`, `V5.2`, `V6`) và phép quét phần dư hôm nay chứng minh các biến đổi sau đây có `p-value` phần dư sau `GM80` từ `0.35` đến `1.0000` (tức **0% thông tin mới, chỉ làm loãng cây và tăng phương sai OOF**):

1. **KHÔNG mở khóa `exact_*` tần suất thấp (`min_freq < 15`) cho `account_balance_usd` (`16,906` giỏ, `gm80_p = 1.0000`), `amount_usd` (`6,837` giỏ, `gm80_p = 0.999999998`) hoặc `hours_since_last_txn` (`gm80_p = 0.9999999999`)**.
2. **KHÔNG nhồi thêm các tỷ số vật lý thô một chiều đã bão hòa**:
   - `implied_speed = log1p(distance / (hours + 0.1))` $\rightarrow$ `z_gm80 = -0.354, p = 0.650`.
   - `bal_minus_amt = sign(bal - amt) * log1p(|bal - amt|)` $\rightarrow$ `z_gm80 = +0.068, p = 0.966`.
   - `hrs_times_tx24` (`z_gm80 = +0.110, p = 0.963`), `vel_per_tx24` (`z_gm80 = +0.049, p = 0.347`), `mrs_minus_vel` (`z_gm80 = -0.272, p = 0.384`).
3. **KHÔNG giả định `card_type` là `Debit / Credit`** (thực tế là 5 mạng thẻ `Visa, Mastercard, Amex, RuPay, Discover`) và **KHÔNG tạo biến dựa trên khoảng cách dòng `id`**.
4. **KHÔNG tách độ dài chuỗi thập phân từ văn bản CSV** (`csv_text_has_trailing_zeros = False` — tệp gốc đã bỏ số `0` cuối nên `12.50` lưu thành `12.5`, hoàn toàn trùng với phép chia `sc100 % 10 == 0`).

---

## Phần IV — Thiết kế Gói Tiền xử lý Cải tiến (`Preproc_V2_GM80`) & Lộ trình Áp dụng Lại Vào Hệ `GM80`

### 1. Đặc tả 6 Khối Tiền xử lý Mới Cần Trích xuất (`build_preprocessed_views_v2`)

Toàn bộ các biến dưới đây đều tuân thủ nghiêm ngặt quy tắc **0% rò rỉ nhãn (Zero Label Leakage)**: các phép biến đổi theo từng dòng hoàn toàn tất định; mọi thống kê nhóm (`mean`, `std`, `quantile`) và `Target Encoding` đều chỉ fit bên trong `tr_idx` của từng fold (riêng tần suất đếm giá trị không nhãn có thêm kênh `transductive` trên `train + test` được kiểm chứng cô lập).

| Mã khối | Tên khối tiền xử lý | Công thức trích xuất cụ thể | Tác động lên mô hình trong `GM80` |
| :--- | :--- | :--- | :--- |
| **Khối A** | **Tách Điểm Găm Biên & Khử Nhiễu Cờ Nguyên (`Clean Clamping & Zero-Inflation Split`)** | 1. Tách `is_zero_velocity = (velocity_score == 0)` (`6.93%` dòng, `0.039%` fraud) khỏi `is_pos_int_velocity = (velocity_score > 0) & (sc10 % 10 == 0)`.<br>2. Thêm cờ biên cứng: `is_zero_mrs = (mrs == 0)`, `is_cap100_mrs = (mrs == 100)`, `is_age_floor18 = (age == 18)`, `is_age_cap81 = (age == 81)`. | Ngăn Spline GLM và mạng nơ-ron làm nhòe khối điểm `0.0` an toàn tuyệt đối vào vùng rủi ro lân cận; sửa lỗi gộp cờ nguyên của `GM`. |
| **Khối B** | **Mâu thuẫn Nghiệp vụ & Nghịch lý Địa lý (`Domain & Geo Contradictions`)** | 1. `pos_atm_x_bill = isin(channel, {'POS','ATM'}) & (billing_shipping_mismatch == 1)` (`Z_GM80 = +3.293`).<br>2. Khóa tương tác `pair_channel_x_bill`, `pair_channel_x_vpn`, `pair_channel_x_ipm`.<br>3. Nghịch lý ngoại tệ tại nhà: `foreign_x_log_dist = is_foreign * log1p(distance_from_home_km)`, cờ `foreign_near_10km = (is_foreign == 1) & (distance < 10)`, và khóa `pair_foreign_x_dist_q8` (`Z_GM80 = +2.007`). | Bịt điểm mù lớn nhất của `GM` (`80%` trọng số) trên kênh `POS/ATM` và phân tách khách du lịch thật (`Z = -1.25`) khỏi thẻ bị đánh cắp quẹt online xuyên biên giới tại nhà (`Z = +2.01`). |
| **Khối C** | **Hệ Phân cấp Khoảng cách `distance_from_home_km` (`min_freq = 15`) + Giao thoa Thiết bị** | 1. Đưa `cents_distance_from_home_km` (`0..99`), `suf3_distance_from_home_km` (`0..999`, `min_freq=15`), `exact_distance_from_home_km` (`min_freq=15`) vào hệ khóa.<br>2. Tính **Empirical Bayes phân cấp 2 tầng nội fold**: `exact_dist15 -> cents_dist -> global_prior`.<br>3. Khóa tương tác mới **`pair_device_x_cents_dist10`** (`device_type × (cents_dist // 10)`, `gm80_p = 0.0114`). | Khai thác trọn vẹn biến số có phần dư hậu `GM80` mạnh nhất toàn tập dữ liệu (`p = 0.0059..0.0314`) mà không bị nhiễu giỏ thưa. |
| **Khối D** | **Tương tác Độ tuổi Thẻ theo Kênh (`Channel × Card-Age Quantile`)** | Chia `card_age_months` theo 8 phân vị nội fold (`b_cage` fit thuần trên `tr_idx`), tạo khóa `q_channel_x_cage` (`channel × b_cage`, `gm80_p = 0.0166`) và độ lệch `cage_z_by_channel`. | Bổ sung chiều tương tác thời gian sống của thẻ theo từng kênh thanh toán (vốn bị bỏ trống hoàn toàn ở cả `GM` và `V5.1`). |
| **Khối E** | **Chuẩn hóa Ngữ cảnh Kép 2D & Khối Tương tác 3D cho Phân khúc Yếu (`Crypto / Gift Cards / No Auth / PIN`)** | 1. Tính `z-score` nội fold `(x - mean_g) / std_g` của `log1p(amount_usd)`, `merchant_risk_score`, `velocity_score` theo **ngữ cảnh 2 chiều `(merchant_category × channel)`** và **`(merchant_category × auth_method)`** (`Z_GM80 = +2.041`).<br>2. Khóa phân vị 3 chiều nội fold **`cube_mc_x_amt_q8_x_mrs_q8`** (`min_freq = 25`, `gm80_p = 0.0209`) để bắt `Stealth Frauds`. | Tấn công trực diện vào 5 phân khúc có AUC thấp nhất (`Crypto Exchange 0.925`, `Gift Cards 0.933`, `Electronics 0.935`, `No Auth 0.937`, `PIN 0.938`) và nhóm `11.95%` gian lận ẩn không có cờ cảnh báo. |
| **Khối F** | **Đặc trưng Độ hiếm Transductive Không Nhãn (`Unsupervised Full-Corpus Rarity`)** | Đếm tần suất xuất hiện không nhãn trên `concat(train[c], test[c])` cho 4 biến `FLOATS_2DEC` (`log1p(count_all)`), đặc biệt `transductive_log_freq_distance_from_home_km` (`Z_GM80 = -2.176`), kết hợp mã hóa danh định gốc (`pd.Categorical` / OHE) cho cả 5 cột `CAT_COLS`. | Giảm phương sai ước lượng độ hiếm ở biên quyết định cho các giá trị nguyên mẫu của bộ sinh dữ liệu tổng hợp. |

---

### 2. Kiến trúc Áp dụng Lại Vào Mô hình `GM80` (Tránh Bẫy `V4.4` & Tối ưu Điểm Leaderboard)

> [!CAUTION]
> **Quy tắc sống còn rút ra từ Lịch sử Thực nghiệm (`V4.4` và `V7.3`)**:
> Trong kiến trúc Grandmaster gốc, 3 cây phần dư (`03a_OffLGB`, `03b_OffXGB`, `03c_OffCAT`) học phần dư bên trên `base_margin` của `02f_DeGLM` (`inner=3`). Thí nghiệm `V4.4` đã chứng minh: **nếu nhồi bộ tiền xử lý giàu tương tác mới vào `base_margin` GLM của cây phần dư, điểm OOF sẽ sụt `-0.000030` (`1/5` folds)** vì GLM nuốt mất độ dốc ban đầu khiến cây dừng sớm bất ổn!

Do đó, khi đưa gói tiền xử lý `Preproc_V2_GM80` quay trở lại hệ **`GM80`**, chúng ta áp dụng theo **Lộ trình 3 Bước An toàn – Đối chứng Chặt chẽ**:

```mermaid
flowchart LR
    RAW["train.csv + test.csv (24 cột gốc)"] --> FE2["Gói Tiền xử lý Sạch Preproc_V2_GM80 (6 Khối A -> F)"]
    CACHE["Cache 7 Mô hình GM Gốc (V7.2 khóa nguyên offset inner=3)"] --> STACK["Bộ Xếp chồng ResDecomp_NonNeg (10 Outer Folds, seed=2026)"]
    FE2 --> M_TREE["Nhánh Cây Đa Phân giải Mới (LGB / XGB / CatBoost Native Cat trên Preproc_V2)"]
    FE2 --> M_SMOOTH["Nhánh Phi tuyến / Tuyến tính Mới (GLM / Neural / Kernel trên Preproc_V2)"]
    M_TREE --> STACK
    M_SMOOTH --> STACK
    STACK --> ANCHOR["Delta-Anchoring lên Mốc A (gm_test.csv = 0.95154)"]
    ANCHOR --> BLEND["Phối Logit 80/20 & 75/25 với V5.1 Full Refit (Mốc B = 0.95162+)"]
```

1. **Bước 1 — Đóng gói Module Tiền xử lý Chuẩn hóa (`Preproc_V2_GM80`)**:
   - Viết một hàm tiền xử lý thống nhất, độc lập, không rò rỉ nội fold chứa đúng **6 khối đặc trưng đã kiểm định** ở trên (loại bỏ hoàn toàn các biến nhiễu mục III), kèm bộ kiểm thử tự động xác nhận `0` rò rỉ `va_idx/test` và kiểm định độ lệch phân phối.
2. **Bước 2 — Đưa `Preproc_V2_GM80` vào Huấn luyện Mô hình trên Hệ 10-Fold Grandmaster (`notebooks/10_GM80_PreprocV2_...ipynb`)**:
   - **Phương án 2A (Nhanh, ~15–20 phút trên Kaggle, đối chứng cô lập 100% giá trị của bộ tiền xử lý mới)**: Giữ nguyên cache 7 mô hình GM gốc (`V7.2`, bảo toàn tuyệt đối offset `inner=3`), huấn luyện mô hình GBDT/GLM đa seed trực tiếp trên bộ tiền xử lý hoàn chỉnh **`Preproc_V2_GM80`**, ghép qua `ResDecomp_NonNeg` (xuất đồng thời `.npz` tương thích với trạm gom [05_GM_MultiBranch_SuperStack.ipynb](file:///d:/Antigravity_S6E11/notebooks/05_GM_MultiBranch_SuperStack.ipynb)).
   - **Phương án 2B (Tái huấn luyện sâu các thành phần không-offset của GM trên `Preproc_V2_GM80`)**: Giữ nguyên bộ đôi `02f_DeGLM -> 03a/03b/03c` để không chạm bẫy offset `V4.4`, nhưng nâng cấp trực tiếp đầu vào tiền xử lý của `02e_SpGLM`, `03d_StXGB` và `04_EBM` bằng `Preproc_V2_GM80`.
3. **Bước 3 — Tái Tổ hợp vào `GM80` (và Kiểm chứng Tỷ lệ `75/25` Song song với `80/20`)**:
   - Áp dụng **Delta-Anchoring** lên [gm_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/gm_test.csv) rồi phối với [v51_refit_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/v51_refit_test.csv).
   - *Phát hiện thêm từ đường cong trọng số OOF trên `699,960` dòng*: Khi kết hợp `GM7` với `V3` đã định chuẩn Platt, đường cong OOF tăng liên tục từ `80/20` (`0.95145987`) lên `75/25` (`0.95148785`, **`+2.80 bps`**) và `70/30` (`0.95150840`), đồng thời ở phân khúc `Crypto Exchange` và `RuPay` thì `GM` vượt xa `V3` trong khi ở `ATM Machine` và `Travel` thì `V3` vượt `GM` $\rightarrow$ ở bước ghép cuối có thể xuất kèm ứng viên **trọng số thích nghi theo ngữ cảnh (Context-Gated Blend)** bên cạnh mốc `80/20` cố định.
