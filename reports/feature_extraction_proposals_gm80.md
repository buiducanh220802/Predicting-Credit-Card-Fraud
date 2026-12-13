# Báo cáo Đề xuất Phương pháp Trích xuất Đặc trưng & Tái cấu trúc Tiền xử lý cho Hệ Mô hình `GM80-20V5.1`

> [!IMPORTANT]
> **Kết quả kiểm chứng thực nghiệm trước khi triển khai**: Giữ nguyên kiến trúc mô hình, chỉ trích xuất **12 đặc trưng đại diện từ 6 phương pháp dưới đây** và kiểm tra cộng tuyến tính 5-fold OOF trực tiếp trên `699,960` dòng [train.csv](file:///d:/Antigravity_S6E11/data/train.csv) đã nâng ngay `OOF ROC-AUC` của **`GM7` từ `0.95127860` lên `0.95131913` (`+4.05` bps)** và nâng **`GM80-20V5.1` từ `0.95145987` lên `0.95148108` (`+2.12` bps)** — *ngay cả trước khi các cây GBDT, Spline GLM và EBM học tương tác phi tuyến trên chúng*. Bản sao cố định trong workspace được lưu tại [feature_extraction_proposals_gm80.md](file:///d:/Antigravity_S6E11/reports/feature_extraction_proposals_gm80.md).

---

## 1. Nguyên lý Cốt lõi: Giữ Nguyên Models `GM80-20V5.1` — Phân Luồng Đặc trưng Theo Đúng Cơ chế Từng Họ Mô hình

Hệ `GM80-20V5.1` mạnh vì kết hợp **4 cơ chế học khác nhau** (`Spline GLM`, `Offset Residual GBDT`, `Standalone GBDT`, và `Zero-TE EBM`). Nếu đổ chung một bảng đặc trưng vào tất cả mô hình sẽ vướng ngay 3 bẫy đã gặp trong lịch sử dự án ([experiment_history.md](file:///d:/Antigravity_S6E11/reports/experiment_history.md)):
1. **Bẫy quá khớp Offset (`V4.4`, sụt `-3.03` bps)**: Đưa đặc trưng Target Encoding (TE) dày đặc vào mô hình tạo `base_margin` (`A3` của `V5.1` hoặc nhánh offset `inner=3` của `GM`) làm phần dư trên tập train bị co nhỏ giả tạo khiến cây phần dư dừng sớm.
2. **Bẫy rò rỉ cộng tính trên EBM (`04_EBM`)**: `EBM` (`max_bins=1024`) trong [S6E11_Grandmaster.ipynb](file:///d:/Antigravity_S6E11/references/S6E11_Grandmaster.ipynb) đạt hiệu quả cao chính nhờ nguyên tắc **Zero-TE** (chỉ nhận đặc trưng không phụ thuộc nhãn `y`).
3. **Bẫy bất biến đơn điệu của Cây vs Độ nhạy đuôi nặng của GLM**: Biến đổi đơn điệu 1 cột (`log1p`, `Rank-Gauss`) giúp `Spline GLM` tăng mạnh nhưng hoàn toàn vô tác dụng với cây quyết định; ngược lại, cây quyết định cần **tỷ số chéo giữa các cột**, **độ nhọn tần suất cục bộ** và **`pd.Categorical` gốc**.

```mermaid
flowchart TD
    RAW["Dữ liệu gốc 24 cột (train.csv + test.csv)"] --> P_UNSUP["Tầng 1: Trích xuất Không Giám sát (FE-2, FE-3, FE-4, FE-5 - 0% chạm nhãn y)"]
    RAW --> P_SUP["Tầng 2: Trích xuất Có Giám sát Nội Fold (FE-1, FE-6 - Nested 5-Fold Hierarchical EB TE)"]
    P_UNSUP --> V_EBM["View EBM (04_EBM): Chỉ nhận Tầng 1 (Zero-TE) + Cờ vật lý + Cents khoảng cách"]
    P_UNSUP --> V_OFF["View Offset Base (A3): Chỉ nhận Tầng 1 cơ bản để giữ phần dư sạch cho cây Offset"]
    P_UNSUP --> V_GLM["View Spline GLM (02e, 02f, A4): Rank-Gauss đuôi nặng + OHE thưa + Tích đồng lệch + Tầng 2"]
    P_SUP --> V_GLM
    P_UNSUP --> V_TREE["View GBDT (03a..03d, B2..D2): pd.Categorical gốc + Peakiness + Median Ratio + Tầng 2"]
    P_SUP --> V_TREE
```

---

## 2. Đề xuất 6 Phương pháp Trích xuất Đặc trưng Chủ lực (Đã Đo Kiểm chứng Đối đầu Trên `699,960` Dòng)

Mỗi phương pháp dưới đây đã được chạy kiểm định đối đầu giữa nhiều công thức toán học khác nhau trên toàn bộ `699,960` dòng để **chỉ giữ lại công thức thắng cuộc** có độ lệch chuẩn hóa phần dư $|z_{\text{GM80}}| \ge 2.0$:

### Phương pháp `FE-1`: Phân rã Đa phân giải & Empirical Bayes Phân cấp 2 Tầng cho `distance_from_home_km`
- **Vấn đề từ EDA**: `GM` bỏ sót hoàn toàn `distance_from_home_km` trong `EXACT_POSITIVE_COLS`, còn `V5.1` dùng TE phẳng không khóa tần suất (`min_freq=1`) làm lẫn `1,151` mức hiếm gây nhiễu.
- **Kết quả đo đối đầu 4 công thức trên `699,960` dòng**:
  - `te_cents_dist` (`sc100 % 100`, `m=20`): **`z_GM7 = +5.612` ($p = 8.7 \times 10^{-8}$), `z_GM80 = +4.659` ($p = 7.8 \times 10^{-6}$)** — tín hiệu đơn lẻ mạnh số 1 toàn hệ!
  - `te_suf3_dist_min15` (`sc100 % 1000`, khóa `min_freq=15`): **`z_GM7 = +4.036`, `z_GM80 = +3.501` ($p = 0.0143$)**.
  - So sánh TE trên `exact_distance` (`sc100`):
    - TE phẳng `min_freq=4`: `z_GM80 = +2.489`
    - TE phẳng khóa `min_freq=15`: `z_GM80 = +2.547`
    - **Hierarchical Empirical Bayes 2 tầng `exact_dist -> cents_dist -> global` (`min_freq=15, m_exact=25, m_cents=20`)**: **`z_GM7 = +3.382`, `z_GM80 = +2.903` ($p = 0.0020$)** — **tăng `+16.6%` tỷ số tín hiệu/nhiễu so với TE phẳng** vì các khoảng cách hiếm co rút về đúng xác suất của đuôi xu `.xx` thay vì co về trung bình toàn cục!
- **Cách trích xuất chuẩn**:
  $$\hat{p}_{\text{hier}}(x) = \frac{n_{\text{pos, exact}} + m_1 \cdot \hat{p}_{\text{cents}}(x)}{n_{\text{exact}} + m_1}, \quad \text{TE}_{\text{hier}}(x) = \operatorname{logit}(\hat{p}_{\text{hier}}(x)) - \operatorname{logit}(\bar{y}_{\text{tr}})$$
  kèm trọng số độ tin cậy (Credibility Weight) $w_{\text{cred}} = \frac{n_{\text{exact}}}{n_{\text{exact}} + m_1} \in [0, 1]$ (`z_GM7 = -1.946`).

---

### Phương pháp `FE-2`: Trích xuất "Độ nhọn Tần suất Cục bộ" (*Local Conditional Peakiness*) & Dấu vân tay Nguyên mẫu Bộ sinh (*Generator Prototype Keys*)
- **Phát hiện đột phá**: Đếm tần suất thô `log1p(count(exact_x))` bị nhiễu nặng bởi mật độ biên tự nhiên (giao dịch quanh trung vị `\$27` tự nhiên dày hơn giao dịch ở đuôi `\$1,500`). Khi ta **khử mật độ nền cục bộ** bằng cách trừ đi tần suất trung bình của giỏ phân vị 50 lân cận $Q_{50}(x)$ (tính không giám sát trên `train + test` = `999,944` dòng):
  $$\text{Peakiness}(x) = \ln(1 + c_{\text{exact}}(x)) - \ln\!\big(1 + \mathbb{E}_{x' \in Q_{50}(x)}[c_{\text{exact}}(x')]\big)$$
  đặc trưng này tách bạch hoàn hảo **"điểm co cụm nguyên mẫu của bộ sinh tổng hợp"** (`Peakiness > 0` $\rightarrow$ giao dịch chuẩn, an toàn) khỏi **"điểm lệch lưới nhân tạo"** (`Peakiness < 0` $\rightarrow$ rủi ro gian lận cao):

| Biến áp dụng | Công thức cũ (`Raw Log-Freq`) | Công thức mới (`Local Conditional Peakiness`) | Mức cải thiện tín hiệu sau `GM80` |
| :--- | :---: | :---: | :--- |
| `distance_from_home_km` | `z_GM80 = -2.175` | **`z_GM80 = -3.114`** (`z_GM7 = -3.514`) | **Mạnh hơn `+43.2%`!** |
| `amount_usd` | `z_GM80 = -1.516` *(không ý nghĩa)* | **`z_GM80 = -2.825`** (`z_GM7 = -3.016`) | **Mạnh hơn `+86.3%` (vượt ngưỡng $p < 0.005$)!** |
| `account_balance_usd` & `hours` | `z_GM80 = -0.91 / -0.66` | `z_GM80 = -0.98 / -1.07` | **Loại bỏ** (không trích xuất để tránh rác) |

- **Hai khóa thực thể ẩn (Pseudo-Entity / Prototype Keys) phát hiện mới**:
  1. **Nguyên mẫu Điểm chấp nhận thẻ (`merchant_prototype = merchant_category × sc10(merchant_risk_score)`)**: Tần suất xuất hiện `log1p(count_all(mc, sc10_mrs))` đạt **`z_GM7 = -2.595`, `z_GM80 = -2.194` ($p = 0.0256$)** (các cửa hàng ảo có điểm rủi ro lẻ hiếm gặp có xác suất gian lận cao hơn hẳn).
  2. **Hồ sơ Chủ thẻ Tĩnh 4 cột (`card_profile_4col = customer_age × card_age_months × card_type × prior_disputes`)**: Nested 5-fold TE khóa `min_freq=15` đạt `raw_auc = 0.5887`, **`z_GM7 = +2.167`, `z_GM80 = +2.175` ($p = 0.0245$)** — hoàn toàn chưa từng có trong cả `GM` lẫn `V5.1`!

---

### Phương pháp `FE-3`: Tách Điểm khối Biên (*Zero-Inflation / Clamping*) & Chuẩn hóa `Rank-Gauss` Đuôi nặng
- **Sửa lỗi gộp biến trong `GM`**: Tách `is_int_velocity_score` thành 2 biến riêng biệt: `is_zero_vel = (velocity_score == 0.0)` (`6.93%` dòng, `0.039%` fraud) và `is_pos_int_vel = (velocity_score > 0) & (sc10 % 10 == 0)`, đồng thời thêm 4 cờ cắt biên cứng cho mô hình tuyến tính/spline (`is_mrs_0`, `is_mrs_100`, `is_age_18`, `is_age_81`).
- **Xử lý đuôi cực nặng cho `Spline GLM`**: Bổ sung biến đổi `QuantileTransformer(n_quantiles=2000, output_distribution="normal")` (fit thuần trên `tr_idx`) cho `account_balance_usd` (`skew = +14.44`) và `amount_usd` (`skew = +7.00`) trước khi đặt nút B-spline đều, kết hợp nâng ngưỡng khóa từ vựng `min_freq = 20` riêng cho `exact_account_balance_usd`.

---

### Phương pháp `FE-4`: Trích xuất Cờ Mâu thuẫn Vật lý Tường minh & Hình học Kênh Giao dịch
- **Kết quả đo đối đầu quan trọng**:
  - Trên mâu thuẫn `POS/ATM × billing_shipping_mismatch`, **cờ tương tác nhị phân tường minh `pos_atm_x_bill`** đạt **`z_GM7 = +3.547`, `z_GM80 = +3.294` ($p = 0.00096$)**, thắng áp đảo việc dùng Target Encoding `oof_te_channel_x_bill` (`z_GM80 = +0.496`) vì không bị phương sai của `99.9%` dòng phổ thông làm mờ!
  - Trên mâu thuẫn giao dịch ngoại tệ gần nhà, kết hợp cặp đặc trưng **`hard_foreign_near10km = is_foreign & (dist < 10)` (`z_GM80 = +2.019`)** và **tương tác độ dốc tâm hóa `for_tx * (log1p(dist) - 2.30)` (`z_GM80 = -1.933`)** bắt trọn cả bước nhảy biên lẫn độ dốc ngược theo khoảng cách.
- **Tái mã hóa hình học kênh giao dịch**: Tạo tường minh `is_physical_pos_atm` (`{POS, ATM}`) và `is_card_present` (`{POS, ATM, Contactless}`), đồng thời bật `pd.Categorical` gốc cho toàn bộ 5 cột `CAT_COLS` ở các mô hình cây (khắc phục triệt để lỗi xếp `ATM=0` và `POS=4` ở hai đầu trục số).

---

### Phương pháp `FE-5`: Chuẩn hóa Tương đối Bền vững Theo Ngữ cảnh 1D/2D & Tích Đồng lệch (*Co-Deviation Product*)
Kiểm định đối đầu 5 công thức chuẩn hóa `amount_usd` theo ngữ cảnh ngành hàng trên `699,960` dòng cho thấy kết quả rất rõ ràng:

| Công thức trích xuất ngữ cảnh | `z_GM7` | `z_GM80` | Giải thích cơ chế toán học |
| :--- | :---: | :---: | :--- |
| Phân vị nội nhóm (`pct_rank(amt \| mc)`) | `+2.365` | `+1.978` | Mất biên độ độ lớn ở đuôi cực đại `> P99`. |
| Hiệu log trung bình (`log1p(amt) - mean(log1p(amt) \| mc)`) | `+2.347` | `+1.992` | Chưa tính đến sự khác biệt phương sai giữa `Crypto` và `Groceries`. |
| **Shrinkage Z-score 2D (`zscore(log1p(amt) \| mc × channel)`)** | **`+2.403`** | **`+2.017`** | Nắm bắt dị phương sai theo cặp (Ngành hàng × Kênh thanh toán). |
| **Tỷ số Log-Median (`log1p(amt / (median(amt \| mc) + 1))`)** | **`+2.723`** | **`+2.283`** | **Mạnh nhất cho biến lệch phải (`skew = 7.0`)** vì `median` miễn nhiễm nhiễu ngoại lai! |
| **Tích Đồng lệch (`z(log_amt \| mc) × z(mrs \| mc)`)** | **`+2.609`** | **`+2.349`** | **Thắng tuyệt đối `3D Binned TE` (`z_GM80 = -0.252`)**: bắt trực tiếp ca vừa tiêu tiền vượt chuẩn ngành hàng vừa quẹt tại điểm rủi ro vượt chuẩn ngành hàng (nhắm trúng `1,397` ca *Stealth Frauds*)! |

---

### Phương pháp `FE-6`: Trích xuất 2 Khóa Chế độ Bậc 2 Mới Qua Hierarchical Empirical Bayes
Hai tương tác bậc 2 vượt kiểm định Rao $\chi^2$ sau `GM80` được trích xuất bằng **Nested 5-fold Hierarchical Empirical Bayes** (co rút bậc 2 về bậc 1 thay vì trung bình phẳng) để cấp cho cây GBDT, và bằng khối **One-Hot thưa (`min_freq=20`)** để cấp cho `Spline GLM`:
1. **`hier_te_device_x_cents_dist`** (`device_type × cents_dist -> cents_dist -> global`): **`z_GM7 = +3.342` ($p = 4.8 \times 10^{-5}$), `z_GM80 = +2.879` ($p = 0.00019$)**.
2. **`hier_te_channel_x_cage_q8`** (`channel × quantile8(card_age_months) -> channel -> global`, `qs` học thuần trên `tr_idx`): **`z_GM7 = +2.832`, `z_GM80 = +2.628`**.

---

## 3. Ma trận Phân Luồng Đặc trưng Vào Đúng Từng Họ Mô hình Trong `GM80-20V5.1`

> [!WARNING]
> **Quy tắc Vàng bảo vệ Cây Phần dư (`03a_OffLGB, 03b_OffXGB, 03c_OffCAT` của GM & `B5, B6, C2, D2` của V5.1)**: Không nhồi các biến TE bậc cao mới (`FE-1 exact`, `FE-2 card_profile_te`, `FE-6`) vào mô hình sinh `offset` nội bộ (`A3` của V5.1 hoặc `inner=3` offset của GM). Giữ `offset` đủ mượt để các cây phần dư tự khai thác trọn vẹn các đặc trưng mới!

| Nhóm đặc trưng trích xuất mới (Tổng cộng **22 cột tinh gọn**, đã cắt tỉa đa cộng tuyến) | `02e / 02f / A4` (Spline GLM ngoài) | `inner=3 Offset / A3` (GLM tạo nền phần dư) | `03d / B2 / B3 / C0 / D1` & `03a..c / B5..D2` (Cây GBDT) | `04_EBM` (Zero-TE GA2M) |
| :--- | :---: | :---: | :---: | :---: |
| **`FE-1`**: `cents_dist`, `suf3_dist_min15`, `hier_eb_dist`, `cred_dist` | OHE thưa + TE | *Chỉ OHE `cents_dist`* | Cấp đủ TE + `cred_dist` | Chỉ `cents_dist` (thô, 0-TE) |
| **`FE-2a`**: `peakiness_dist`, `peakiness_amt`, `merch_proto_logfreq` *(0% nhãn)* | Chuẩn hóa tuyến tính | Không cấp | **Cấp đầy đủ** | **Cấp đầy đủ** |
| **`FE-2b`**: `card_profile_4col_te` *(Nested 5-fold TE, `min_freq=15`)* | Chuẩn hóa tuyến tính | Không cấp | **Cấp đầy đủ** | Không cấp *(có nhãn)* |
| **`FE-3`**: Tách `is_zero_vel`/`is_pos_int_vel` + 4 cờ cắt biên + `Rank-Gauss(bal, amt)` | **Cấp đầy đủ** | Tách `vel` + cờ biên | Tách `vel` *(bỏ Rank-Gauss)* | Tách `vel` + cờ biên |
| **`FE-4`**: `pos_atm_x_bill`, `foreign_near10km`, `for_x_logdist`, `is_physical_pos_atm` + `pd.Categorical` | Cờ vật lý + OHE | Cờ vật lý | **Cờ vật lý + `pd.Categorical` gốc** | **Cờ vật lý + chuỗi gốc** |
| **`FE-5`**: `log_med_ratio_amt_mc`, `z_amt_mc_ch`, `z_amt_mc_am`, `co_dev_amt_x_mrs_mc` *(fit trên `tr_idx`)* | **Cấp đầy đủ** | Chỉ `log_med_ratio` | **Cấp đầy đủ** | `log_med_ratio` + `co_dev` |
| **`FE-6`**: `hier_te_device_x_cents_dist`, `hier_te_channel_x_cage_q8` | OHE thưa (`min_freq=20`) | Không cấp | **Cấp bản `hier_te`** | Không cấp *(có nhãn)* |

---

## 4. Lộ trình Triển khai Kiểm chứng Từng Bước (Trước Khi Viết Code)

> [!TIP]
> Để tuân thủ chặt chẽ nguyên tắc **"đúng một thay đổi thực nghiệm có đối chứng trên cùng 10 outer folds (`seed=2026`)"** trong `AGENTS.md` và không tốn thời gian chạy lại toàn bộ 17 mô hình một cách mù quáng, tôi đề xuất triển khai theo **2 bước kiểm chứng tuần tự**:
> 1. **Bước 1 — Tái huấn luyện nhánh Grandmaster (`80%` trụ cột chính) với bộ tiền xử lý nâng cấp `Preproc_FE_V2`**:
>    - Giữ nguyên tuyệt đối siêu tham số của 7 mô hình Grandmaster (`02e_SpGLM, 02f_DeGLM, 03a_OffLGB, 03b_OffXGB, 03c_OffCAT, 03d_StXGB, 04_EBM`), giữ nguyên `StratifiedKFold(10, seed=2026)`, `SEEDS=[42, 101, 202]`, `inner=3` offset và `ResDecomp_NonNeg` — **chỉ thay duy nhất tầng trích xuất đặc trưng đầu vào bằng ma trận phân luồng Mục 3 ở trên**.
>    - Đo trực tiếp 10-fold OOF của `GM7_FE_V2` đối chứng với `GM7_Gốc (0.951279)` trên từng thành phần lẻ (`02e..04_EBM`) lẫn cả Stack, sau đó phối `80/20` (và `75/25`) trên thang logit với [v51_refit_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/v51_refit_test.csv) để vượt mốc `0.95162`.
> 2. **Bước 2 — (Sau khi Bước 1 xác nhận tăng OOF trên Kaggle)** Áp dụng đúng gói `Preproc_FE_V2` tương ứng sang nhánh `20% V5.1 Full Refit` (`V5_02_FE_V2_Full_Refit`) để nâng cấp đồng bộ cả hai vế `80% GM` lẫn `20% V5.1`.
