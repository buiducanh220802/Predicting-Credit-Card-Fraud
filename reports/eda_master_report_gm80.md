# Báo cáo EDA Chuyên sâu Toàn diện & Bản Thiết kế Tiền xử lý Đầu vào (`Preproc_V2`) cho Hệ `GM80`

> [!IMPORTANT]
> Báo cáo này được thực thi định lượng trực tiếp trên toàn bộ **`699,960` dòng** [train.csv](file:///d:/Antigravity_S6E11/data/train.csv), **`299,984` dòng** [test.csv](file:///d:/Antigravity_S6E11/data/test.csv) (`999,944` dòng tổng cộng) và đối chiếu trực tiếp trên **phần dư ngoài mẫu đã định chuẩn Platt của `GM7` (`OOF = 0.951279`) và `GM80` (`OOF = 0.951460`, tương ứng Mốc B `0.95162` Public LB)**. Bản sao cố định trong workspace cũng được lưu tại [eda_master_report_gm80.md](file:///d:/Antigravity_S6E11/reports/eda_master_report_gm80.md).

```mermaid
flowchart LR
    A["1. EDA 10 Trụ cột (999,944 dòng)"] --> B["2. Lọc tín hiệu dư sau GM80 (Rao Chi2 & Z-test)"]
    B --> C["3. Trích xuất gói Preproc_V2 (Mô-đun P1 - P4)"]
    C --> D["4A. Nhánh bổ sung neo lên V7.2 + GM80"]
    C --> E["4B. Tái huấn luyện lõi GM7_PreprocV2 + V5.1 (80/20)"]
```

---

## Phần I. Danh mục 10 Công việc EDA Bắt buộc Phải Làm Trước Khi Sửa Tiền xử lý

Trước khi trích xuất bất kỳ đặc trưng hay phép chuẩn hóa mới nào đưa vào `GM80`, quy trình EDA trên dữ liệu bảng tổng hợp (synthetic tabular) phải đi qua **10 hạng mục kiểm định theo đúng thứ tự dưới đây** để vừa tìm ra tín hiệu thật còn sót sau `GM80`, vừa loại bỏ biến đổi gây nhiễu/rò rỉ:

| STT | Hạng mục công việc EDA cần làm trước | Câu hỏi kỹ thuật cần trả lời cho khâu Tiền xử lý | Kết quả kiểm định trên S6E11 (`999,944` dòng) |
| :---: | :--- | :--- | :--- |
| **1** | **Kiểm định toàn vẹn, giá trị khuyết, số âm & trùng lặp 24 cột** | Có cần imputer, cờ `is_na`, cắt số âm hay xử lý dòng trùng giữa Train–Test không? | `0` NA, `0` số âm trên mọi cột, `0` dòng trùng khớp cả 24 cột; có `40,375` dòng trùng hồ sơ thẻ 5 cột. |
| **2** | **Kiểm định tính dừng theo `id` & tự tương quan chuỗi dòng** | Thứ tự dòng / `id` có mang thông tin thời gian hay rò rỉ nhãn không? Có được tạo lag/rolling theo `id` không? | `id` hoàn toàn ngẫu nhiên i.i.d. ($\chi^2$ 10 deciles $p = 0.4054$, tự tương quan bậc 1 $r = -0.00089$). **Cấm dùng `id`/lag.** |
| **3** | **Kiểm định lệch phân phối Train–Test & Adversarial Validation** | Tập `test.csv` có bị trôi phân phối so với `train.csv` không? Độ phủ từ vựng `exact` sang `test` đạt bao nhiêu %? | **3-fold Adversarial AUC = `0.50160`** (thuần i.i.d.). Riêng độ phủ `exact` tại `min_freq >= 15` của `account_balance_usd` chỉ đạt **`83.96%`** (cần nâng ngưỡng khóa từ vựng!). |
| **4** | **Giải phẫu dấu vết bộ sinh tổng hợp (Quantization & Rarity)** | Những cột nào có gai phần lẻ thập phân (`.00, .49, .99`), đuôi `suf3`, hoặc hiệu ứng độ hiếm chưa được `GM80` học? | **`distance_from_home_km`** là mỏ tín hiệu lớn nhất bị `GM` bỏ sót (`cents` $p = 0.0059$, `suf3` $p = 0.0245$, `exact_min15` $p = 0.0314$ **sau cả `GM80`**; tần suất transductive $z = -2.18$). |
| **5** | **Quét điểm khối tại biên (Zero-Inflation, Clamping & Lỗi gộp biến)** | Có cột liên tục nào bị dồn cục ở `0`, sàn `min` hoặc trần `max` làm méo `StandardScaler` / `SplineTransformer` không? | Phát hiện **4 gai biên cực mạnh** (`velocity == 0`: `6.93%` dòng, fraud `0.039%`; `mrs == 0`: `0%` fraud; `mrs == 100`: `12.5%` fraud; `age == 81`: `11,485` dòng dồn trần) + **1 lỗi gộp biến trong `GM`** (`is_int_velocity_score` trộn `0.0` với `10.0, 20.0...`). |
| **6** | **Kiểm định mâu thuẫn vật lý & nghiệp vụ thẻ (Domain Contradictions)** | Các tổ hợp phi vật lý do bộ sinh tạo ra có đang bị `GM80` dự đoán sai lệch hệ thống không? | Phát hiện **2 mâu thuẫn còn dư tín hiệu lớn sau `GM80`**: `pos_atm_x_bill` (`18.07%` fraud, **$z_{\text{GM80}} = +3.293$**) và `foreign_x_near_10km` (`13.00%` fraud, **$z_{\text{GM80}} = +2.007$**). |
| **7** | **Phân tích cấu trúc mã hóa biến phân loại (Categorical Geometry)** | Việc 4 mô hình cây của `GM` ép 5 biến `CAT_COLS` thành số thực `0..11` theo thứ tự chữ cái gây méo mặt cắt như thế nào? | Thứ tự chữ cái xếp `ATM=0, Contactless=1, In-App=2, Online=3, POS=4` (kênh vật lý nằm hai đầu, kênh số ở giữa!), cản trở cây nông tách nhóm kênh vật lý vs kênh số. |
| **8** | **Kiểm định chuẩn hóa tương đối theo ngữ cảnh 1D & 2D (Group Z-Scores)** | Các biến tiền tệ/rủi ro cần chuẩn hóa theo trung bình, trung vị hay `Z-score` của ngữ cảnh nào để còn thông tin mới sau `GM80`? | **`log1p(amount_usd)` chuẩn hóa Z-score theo `mc`, `mc × channel` và `mc × auth_method`** vẫn còn dư tín hiệu dương có ý nghĩa sau cả `GM7` ($z = +2.42$) và `GM80` ($z = +2.04$). |
| **9** | **Quét toàn cục tương tác bậc 2 & bậc 3 trên phần dư Rao $\chi^2$ sau `GM80`** | Ngoài 10 cặp `pair_*` có sẵn, còn cặp/bộ ba nào vượt kiểm định phần dư sau khi đã trừ dự đoán của `GM80`? | Phát hiện 2 cặp bậc 2 hoàn toàn mới (`device_type × cents_dist_10` $p = 0.0114$; `channel × card_age_q8` $p = 0.0166$) và 1 khối bậc 3 (`mc × amt_q8 × mrs_q8` $p = 0.0209$). |
| **10** | **Giải phẫu lỗi của `GM80` (Stealth Frauds, False Alarms & Vùng trũng phân khúc)** | `GM80` đang bỏ lọt nhóm gian lận nào và đang yếu nhất ở phân khúc ngành hàng/phương thức nào? | `11.95%` ca gian lận (`1,397` ca) bị chấm `p < 0.015` (ẩn toàn bộ cờ boolean, chỉ lộ qua lệch chi tiêu/tuổi/rủi ro tinh vi); vùng trũng thấp nhất là `Crypto Exchange` (`AUC = 0.9252`, bị lùi `-0.00031` khi trộn V3) và `Gift Cards` (`0.9326`). |

---

## Phần II. Hồ sơ Định lượng Toàn cảnh 24 Biến Gốc & Phân khúc

### 2.1. Bảng kiểm định 13 biến số học ([train.csv](file:///d:/Antigravity_S6E11/data/train.csv) vs [test.csv](file:///d:/Antigravity_S6E11/data/test.csv))

| Biến số | Kiểu / Thang lẻ | Số mức duy nhất (Train) | Min – P50 – P99 – Max | Độ lệch (`Skew`) | Gai biên / Điểm khối đặc biệt (Tỷ lệ dòng & Fraud Rate) | Độ phủ Test (`exact` / `freq>=15`) | KS `p-val` (Tr vs Te) | AUC đơn biến |
| :--- | :---: | ---: | :--- | ---: | :--- | :---: | ---: | ---: |
| `merchant_risk_score` | 1 số lẻ | `950` | `0.0 – 34.2 – 72.0 – 100.0` | `+0.62` | Sàn `=0.0` (`0.23%`, **`0.00%` fraud**); Trần `=100.0` (`216` dòng, **`12.50%` fraud**) | `100.0%` / `99.88%` | `0.285` | **`0.7489`** |
| `velocity_score` | 1 số lẻ | `666` | `0.0 – 18.6 – 46.1 – 72.9` | `+0.26` | **Zero-inflated `=0.0`: `48,499` dòng (`6.93%`), chỉ `0.039%` fraud (`0.023x`)!** | `100.0%` / `99.91%` | `0.815` | **`0.7108`** |
| `cvv_retry_count` | Số nguyên | `4` (`0..3`) | `0 – 0 – 1 – 3` | `+3.32` | `=0` (`91.73%`, `0.93%` fraud); `=3` (`25` dòng, **`36.00%` fraud**) | `100.0%` / `100.0%` | `1.000` | **`0.7081`** |
| `customer_age` | Số nguyên | `64` (`18..81`) | `18 – 52 – 81 – 81` | `-0.14` | Sàn `=18` (`5,381` dòng, `0.22%` fraud); **Trần dồn cục `=81`: `11,485` dòng (`1.64%`), `2.47%` fraud** | `100.0%` / `100.0%` | `0.999` | `0.6247` |
| `txn_count_last_24h` | Số nguyên | `12` (`0..11`) | `0 – 3 – 7 – 11` | `+0.44` | `=0` (`18,462` dòng = `2.64%`, **`0.233%` fraud**) | `100.0%` / `100.0%` | `1.000` | `0.6203` |
| `hours_since_last_txn` | 2 số lẻ | `3,633` | `0.01 – 4.73 – 29.38 – 51.98` | `+1.82` | Cực ngắn `<=0.10h` (`6,550` dòng, **`4.75%` fraud = `2.84x`**) | `99.95%` / `98.98%` | `0.820` | `0.4318` *(đảo dấu: `0.5682`)* |
| `amount_usd` | 2 số lẻ | `13,387` | `1.00 – 27.25 – 936.95 – 6872.69` | **`+7.00`** | `.49` (`2.49%` fraud), `.00` (`2.09%`), `.99` (`1.46%`) | `99.46%` / `95.49%` | `0.706` | `0.5448` |
| `prior_disputes` | Số nguyên | `5` (`0..4`) | `0 – 0 – 1 – 4` | `+2.38` | `=0` (`85.49%`, `1.55%` fraud); `>=1` (`14.51%`, `2.39%` fraud) | `100.0%` / `100.0%` | `0.999` | `0.5322` |
| `day_of_week` | Số nguyên | `7` (`0..6`) | `0 – 3 – 6 – 6` | `+0.02` | Phân bố đều ~`14.3%`/ngày; lệch mẫu nhẹ Train–Test (`KS=0.0038`) | `100.0%` / `100.0%` | `0.0043` | `0.5081` |
| `account_balance_usd` | 2 số lẻ | **`43,317`** | `58.25 – 1382.7 – 9082.8 – 99701.4` | **`+14.44`** | Đuôi cực nặng (`max ~ \$100k`), **0 số âm**; **`16.04%` dòng Test có tần suất Train `< 15`!** | `97.78%` / **`83.96%`** | `0.463` | `0.5063` |
| `distance_from_home_km` | 2 số lẻ | `4,365` | `0.00 – 10.22 – 47.86 – 57.93` | `+1.06` | `.00` (`2.08%` fraud); chứa phần dư số học lớn nhất sau `GM80` | `99.96%` / `99.18%` | `0.389` | `0.5039` |
| `card_age_months` | Số nguyên | `49` (`25..73`) | `25 – 47 – 60 – 73` | `+0.13` | Cắt sàn cứng tại `>= 25` tháng (không có thẻ `< 2` năm!) | `100.0%` / `99.99%` | `0.101` | `0.5019` |
| `time_of_day_hour` | Số nguyên | `24` (`0..23`) | `0 – 12 – 23 – 23` | `-0.06` | Phân bố phẳng theo giờ đơn lẻ (`~1.67%` fraud) | `100.0%` / `100.0%` | `0.679` | `0.4998` |

### 2.2. Giải phẫu 6 cờ rủi ro nhị phân (`BOOL_COLS`) & Vùng trũng `ROC-AUC` trên 5 biến danh định (`CAT_COLS`)

- **Hệ số nhân rủi ro của 6 cờ `BOOL_COLS`**: `ip_country_mismatch` (**`22.25%` fraud = `13.32x`**), `is_ai_generated_scam_attempt` (**`20.89%` = `12.51x`**), `billing_shipping_mismatch` (**`17.57%` = `10.52x`**), `is_foreign_transaction` (**`17.28%` = `10.35x`**), `used_vpn` (**`8.17%` = `4.89x`**), `is_new_merchant` (**`5.55%` = `3.32x`**).
- **Vùng trũng hiệu năng `ROC-AUC` của `GM80` theo phân khúc**:
  - `merchant_category`: **`Crypto Exchange`** (`0.925240` — bị tụt `-0.000313` khi trộn V3 vì V3 chỉ đạt `0.920972`!), **`Gift Cards`** (`0.932603`), **`Electronics`** (`0.935474`), **`Gaming`** (`0.939917`), **`Online Retail`** (`0.940614`, chiếm `22.2%` toàn tập).
  - `auth_method`: **`No Authentication`** (`0.937181`) và **`PIN`** (`0.938035`).
  - `device_type` & `channel`: **`ATM Machine`** (`0.938352`) và **`ATM`** (`0.942054`).
  - `card_type` *(lưu ý từ EDA: cột này là **Mạng lưới thẻ** `Visa, Mastercard, Amex, RuPay, Discover`, không phải `Debit/Credit`)*: **`RuPay`** thấp nhất (`0.946469`, tụt `-0.000056` khi trộn V3).

---

## Phần III. 7 Phát hiện Chuyên sâu Có Ý nghĩa Thống kê Còn Bỏ Sót Sau `GM7` & `GM80`

### 1. Lỗ hổng `distance_from_home_km` & Tần suất Transductive Không Giám sát (`train + test`)
Trong [S6E11_Grandmaster.ipynb](file:///d:/Antigravity_S6E11/references/S6E11_Grandmaster.ipynb), `EXACT_POSITIVE_COLS` loại bỏ hoàn toàn `distance_from_home_km`. Kiểm định phần dư Rao $\chi^2$ chứng minh đây là cột duy nhất còn dư tín hiệu số học mạnh sau cả `GM7` lẫn `GM80`:
- **`cents_distance_from_home_km`** (`100` mức): Sau `GM7` $\chi^2 = 162.10$ (**$p = 6.54 \times 10^{-5}$**); **sau `GM80` $\chi^2 = 137.96$ ($p = 0.00591$)**.
- **`suf3_distance_from_home_km`** (`992` mức): Sau `GM7` $p = 0.00336$; **sau `GM80` $p = 0.0245$**.
- **`exact_distance_from_home_km` lọc `min_freq >= 15`** (`3,214` mức, phủ **`99.18%`** `test.csv`): Sau `GM7` $p = 0.00250$; **sau `GM80` $p = 0.0314$** (nếu hạ xuống `min_freq = 5`, nhiễu mức hiếm làm $p$ loãng ra `0.1013`).
- **Tần suất Transductive `log1p(count_train_plus_test)`** trên `999,944` dòng (không chạm nhãn): đạt **$z_{\text{GM7}} = -2.469, z_{\text{GM80}} = -2.176$** (phân giỏ độ hiếm transductive có $p_{\text{GM7}} = 0.0124$, mạnh gấp **7 lần** đếm riêng trên train $p = 0.0861$).

### 2. Hai Mâu thuẫn Vật lý Còn Sót Mạnh Nhất Sau Cả `GM80`
- **`pos_atm_x_bill = ((channel ∈ {'POS', 'ATM'}) & (billing_shipping_mismatch == 1))`** (`703` dòng, **`18.07%` fraud = `10.82x`**): Sau `GM7` còn **$z = +3.544$ ($p = 0.00039$)**; **sau `GM80` vẫn còn $z = +3.293$ ($p = 0.00099$)**! Nguyên nhân: `GM` thiếu cặp `channel × bill`, đồng thời mã hóa chữ cái xếp `ATM = 0` và `POS = 4` nằm ở hai cực đối diện của trục số.
- **`foreign_x_near_10km = ((is_foreign_transaction == 1) & (distance_from_home_km < 10.0))`** (`5,955` dòng = một nửa giao dịch ngoại tệ, **`13.00%` fraud = `7.78x`**): Cả `GM7` (**$z = +2.166$**) lẫn `GM80` (**$z = +2.007$**) đều đánh giá thấp rủi ro nhóm này.

### 3. Lỗi Gộp Điểm Khối `0.0` trong `is_int_velocity_score` của `GM` & Bẫy Đuôi Nặng `account_balance_usd`
- `GM` định nghĩa `is_int_velocity_score = (sc10 % 10 == 0)`, vô tình **trộn chung `48,499` dòng `velocity_score == 0.0` (`0.039%` fraud — siêu an toàn) với các số nguyên dương `10.0, 20.0...` (`~2.5%` fraud — rủi ro gấp 64 lần)**!
- `account_balance_usd` có `skew = +14.44` và `43,317` mức duy nhất (`16.04%` dòng Test có tần suất Train `< 15`), cần khóa `min_freq >= 20` và biến đổi `Rank-Gauss` nội fold.

### 4. Chuẩn hóa Z-Score Theo Ngữ cảnh Nhóm 1D & 2D (`mc`, `mc × channel`, `mc × auth_method`)
- Độ lệch chuẩn hóa nội nhóm **`zscore(log1p(amount_usd) | group)`** vẫn giữ tín hiệu phần dư dương vượt ngưỡng ý nghĩa sau `GM80` trên cả 3 ngữ cảnh: theo `mc` (**$z = +2.016$**), theo `mc × channel` (**$z = +2.034$**, $p_{q20,\text{GM7}} = 0.0415$), và theo `mc × auth_method` (**$z = +2.041$**).
- Khối tương tác 3 chiều **`merchant_category × amt_q8 × mrs_q8`** còn dư $\chi^2 = 641.98$ ($p = 0.0085$) sau `GM7` và **$\chi^2 = 629.13$ ($p = 0.0209$) sau `GM80`**.

### 5. Hai Tương tác Bậc 2 Mới Chưa Từng Xuất hiện Trong Cả `GM` Lẫn `V5.1`
- **`device_type × cents_dst_10`**: $p_{\text{GM7}} = 0.0079$, **$p_{\text{GM80}} = 0.0114$** ($\chi^2 = 110.36, \text{dof} = 79$).
- **`channel × cage_q8`** (`channel × card_age_months`): $p_{\text{GM7}} = 0.0069$, **$p_{\text{GM80}} = 0.0166$** ($\chi^2 = 60.08, \text{dof} = 39$).

### 6. Chân dung `1,397` Ca Gian lận Ẩn Mình ("Stealth Frauds" `p < 0.015` = `11.95%` tổng gian lận)
Nhóm này ẩn sạch cả 6 cờ boolean (`cvv_retry = 0.09` vs `0.08` âm; `ip_mismatch = 1.65%` vs `1.37%` âm), chỉ lộ diện qua dịch chuyển liên tục đồng thời trên `amount_usd` (`\$94.1` vs `\$79.4`), `customer_age` (`55.4` vs `51.3`), `velocity_score` (`22.1` vs `18.8`) và `merchant_risk_score` (`39.4` vs `35.0`) $\rightarrow$ chứng minh vai trò quyết định của `Group Z-score` và `Rank-Gauss`.

### 7. Đường cong Trọng số Phối `GM` vs `V3/V5.1` trên `699,960` Dòng OOF
`GM7` (`0.9512786`) $\rightarrow$ `85/15` (`0.9514250`) $\rightarrow$ **`80/20` (`0.9514599`, Mốc B)** $\rightarrow$ **`75/25` (`0.9514878`, `+0.0000279` trên OOF)**.

---

## Phần IV. Các Hạng mục Loại trừ ("Negative Controls" — Cấm Đưa Vào Tiền xử lý)

> [!WARNING]
> Để tránh làm loãng `colsample_bytree` hoặc gây rò rỉ/overfit, tuyệt đối **KHÔNG** đưa 5 nhóm sau vào `Preproc_V2`:
> 1. Cột `id` hoặc bất kỳ đặc trưng lag/rolling theo thứ tự dòng ($p = 0.4054$).
> 2. Hàng loạt tỷ số chia toàn cục ngây thơ (`amt/bal`, `dist/hours`, `vel/tx24`, `mrs-vel`, `age - card_age/12`) vì toàn bộ đều có $|z_{\text{GM80}}| \le 0.97$ và $p \ge 0.34$.
> 3. Khóa `exact_*` cho `time_of_day_hour`, `day_of_week`, `prior_disputes` ($p = 0.78..0.99$) hoặc hạ `min_freq < 15` cho `account_balance_usd` / `distance_from_home_km`.
> 4. Tách chuỗi tìm số `0` thừa sau dấu chấm (`"12.50"` vs `"12.5"`) vì tệp CSV gốc không lưu số `0` tận cùng.
> 5. Sửa trực tiếp `off_tr` (`inner=3` offset) bên trong 3 cây phần dư cũ nếu dùng lại checkpoint cũ (bài học `V4.4` & `V7.3`).

---

## Phần V. Đặc tả Gói Tiền xử lý `Preproc_V2` & 2 Phương án Đưa Ngược Vào `GM80`

### 4 Mô-đun Tiền xử lý Sẵn sàng Trích xuất (`Preproc_V2`)
1. **Mô-đun `P1` (Sửa lỗi Điểm khối Biên & Cờ Vật lý — không phụ thuộc nhãn)**:
   - Tách `is_zero_velocity = (vel == 0)` khỏi `is_pos_int_velocity = (vel > 0) & (sc10 % 10 == 0)`.
   - Cờ biên: `is_mrs_zero`, `is_mrs_cap100`, `is_age_floor18`, `is_age_cap81`, `is_tx24_zero`.
   - Cờ kênh ngữ nghĩa & mâu thuẫn: `is_physical_pos_atm`, `is_card_present`, `contradict_pos_atm_bill`, `contradict_pos_atm_ip_or_vpn`, `contradict_foreign_near10km`, `log_foreign_dist_interact`.
2. **Mô-đun `P2` (Khóa Số học `distance_from_home_km`, Ngưỡng `min_freq` Thích nghi & Tần suất Transductive)**:
   - Khóa `cents_distance`, `tenths_distance`, `suf3_distance`, `exact_distance`.
   - Khóa từ vựng nội fold phân tầng: `min_freq = 20` cho `account_balance_usd`, `15` cho `distance / amount / hours`, `10` cho `suf3 / pair`.
   - Nested 5-fold Empirical Bayes 2 tầng `exact_distance -> cents_distance -> global` (`m=25, 20`) + tần suất không giám sát `log1p(count_train_plus_test)` cho 4 cột `FLOATS_2DEC`.
3. **Mô-đun `P3` (Chuẩn hóa Dị phương sai Nội Fold 1D/2D & Tương tác Rao $\chi^2$ Mới)**:
   - Group Z-scores có làm trơn Shrinkage trên `tr_idx`: `z_log_amt_by_mc`, `z_mrs_by_mc`, `z_log_amt_by_mc_ch`, `z_log_amt_by_mc_am`, `prod_z_amt_x_z_mrs_mc` (`z_log_amt_by_mc * z_mrs_by_mc`), kèm `Rank-Gauss` nội fold cho `account_balance_usd` và `amount_usd`.
   - 3 khóa cặp rời rạc mới: `pair_channel_x_bill`, `pair_channel_x_cage_q8`, `pair_device_x_cents_dist10`.
4. **Mô-đun `P4` (Phân hoạch Danh định Gốc `pd.Categorical` Cho Toàn bộ Mô hình Cây)**:
   - Cấp `pd.Categorical` gốc (khóa từ vựng trên `tr_idx`) để cây tách tập con tối ưu Fisher tại các vùng trũng `Crypto Exchange`, `Gift Cards`, `POS/ATM`.

> [!TIP]
> **Hai phương án áp dụng `Preproc_V2` ngược lại vào mô hình `GM80` ở bước tiếp theo**:
> - **Phương án A (Nhanh ~15–20 phút trên Kaggle, rủi ro bằng 0)**: Giữ nguyên cache 7 mô hình `V7.2`, trích xuất trọn bộ `Preproc_V2 (P1–P4)` thành một mô-đun mô hình bổ sung hợp nhất (`PreprocV2_Pack`), ghép vào `GM7` qua `ResDecomp_NonNeg` trên đúng 10 outer folds `seed=2026` rồi neo **Delta-Anchoring `80/20` (và `75/25`)** trực tiếp lên nền **`0.95162`**.
> - **Phương án B (Tái huấn luyện nâng cấp trực tiếp lõi `GM7_PreprocV2` từ gốc)**: Thay trực tiếp bộ tiền xử lý `build_digit_trie_views` + `FastFoldInductiveEncoder` bên trong toàn bộ 7 mô hình của Grandmaster bằng `Preproc_V2` (sửa lỗi `is_int_velocity`, thêm `P1–P4`, bật `categorical` cho cây), đo đối chứng trực tiếp 10-fold OOF của `GM7_PreprocV2` với `GM7_Gốc (0.951279)`, rồi phối `80/20` (và `75/25`) với [v51_refit_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/v51_refit_test.csv) để tạo bản **`GM80_PreprocV2`** hoàn chỉnh!
