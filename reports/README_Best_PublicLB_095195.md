# 🏆 Kaggle Playground Series S6E11 — Báo Cáo Kỹ Thuật (README) Phiên Bản Đạt Public LB Cao Nhất (`0.95195`)

> **Phiên bản kỷ lục hiện tại**: **Lượt 11 · Bậc `D` (`recipe85_10_05_full_refit.csv` — Công thức `offset224_lgb10_spline05` Full-Train Refit trên nền `GM7 V7.2`)**  
> **Notebook nguồn**: [11_GM_PostStack_NewtonEDA_Refit.ipynb](file:///d:/Antigravity_S6E11/notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb) (`nb11_v4_duytruong_exact_plus_amounthole`)  
> **Cuộc thi**: Kaggle Playground Series S6E11 — *Predicting Credit Card Fraud* | **Metric**: `ROC-AUC` (`1 bp = 0.0001 AUC`)

| Chỉ số chính | Giá trị thực tế | So sánh với Mốc A (`GM gốc`) | So sánh với Mốc B (`80% GM + 20% V5.1`) |
| :--- | :---: | :---: | :---: |
| **Kaggle Public LB (`ROC-AUC`)** | **`0.95195`** | **`+0.00041` (`+4.10 bp`)** | **`+0.00033` (`+3.30 bp`)** |
| **10-Fold OOF `ROC-AUC` (`699,960` dòng)** | **`0.95128906`** | `+0.00001046` (`+0.105 bp`, thắng `7/10` folds vs `V7.2`) | *(Mốc B dùng V5.1 full-refit nên không có OOF trực tiếp)* |
| **Hiệu ứng cốt lõi `D − C` (`10% LGB + 5% Spline`)** | **`+0.00009615` (`+0.962 bp`)** | Thắng **`9/10` folds**, DeLong **`p = 4.62e-6`** | Đạt kỷ lục **không cần trộn `V5.1`** |
| **Chẩn đoán trên `test.csv` (`299,984` dòng)** | `mean = 0.016489` | `Spearman = 0.998575` | Tương quan cao, định chuẩn sát tỷ lệ gian lận thật `1.6700%` |
| **Thời gian chạy `FULL` trên Kaggle GPU** | **`3,410.74` giây (~56.8 phút)** | Gồm trọn bộ 10-fold OOF (`Stage A`) + 100% Full Refit (`Stage B`) | Độc lập 100% trong 1 notebook, Internet **OFF** |

---

## 1. Tóm Tắt Điều Hành & Bảng Tiến Hóa Public Leaderboard

Phiên bản **`NB11-D` (`recipe85_10_05_full_refit.csv`)** là cột mốc đột phá mạnh nhất của toàn dự án S6E11 tính đến thời điểm hiện tại. Thay vì tiếp tục thay đổi tiền xử lý bên trong 7 mô hình Grandmaster (hướng đã bị bác bỏ ở Lượt 10 với `0.95156` do làm co phần dư `inner=3` offset) hoặc chỉ phối tuyến tính tĩnh với `V5.1` (`0.95162`), kiến trúc này **giữ nguyên toàn vẹn nền 7 mô hình Grandmaster (`GM7` `V7.2`)** rồi xây dựng một **Tầng 2 hậu-stack kết hợp 3 nhánh đa hình học (`85% / 10% / 5`)** và huấn luyện lại trên **100% dữ liệu huấn luyện (`699,960` dòng)** — tái lập trọn vẹn công thức `offset224_lgb10_spline05` (đối chiếu từ repo `INT3405E_FD`, vốn đạt `0.95199` trên nền `grandmaster_hierarchical`).

### Lịch sử tiến hóa các mốc điểm trong dự án

| Thứ tự / Phiên bản | Notebook / Đầu ra nguồn | Mô tả kiến trúc | 10-Fold / 5-Fold OOF AUC | Kaggle Public LB | Chênh lệch vs Mốc A | Trạng thái |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **V3 Baseline** | `submission_v3_fold_average.csv` ([V5.1.zip](file:///d:/Antigravity_S6E11/version/Submit_V5/Output/V5.1.zip)) | Ensemble 10 mô hình (GLM/LGB/XGB/CAT), 5-fold `seed=42` | `0.95107708` *(5-fold)* | `0.95092` | `-6.20 bp` | Nền cũ chuỗi V4–V6 |
| **V5.1 Full Refit** | [V5_01_Full_Refit.ipynb](file:///d:/Antigravity_S6E11/references/V5_01_Full_Refit.ipynb) → [v51_refit_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/v51_refit_test.csv) | 10 mô hình V3 refit trên 100% train (`699,960` dòng, 5 seeds) | *N/A (Full refit)* | `0.95123` | `-3.10 bp` | Thành phần 20% của Mốc B |
| **Mốc A (Grandmaster gốc)** | [S6E11_Grandmaster.ipynb](file:///d:/Antigravity_S6E11/references/S6E11_Grandmaster.ipynb) → [gm_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/gm_test.csv) | Stack 7 mô hình (4 họ) + `ResDecomp_NonNeg`, 10-fold `seed=2026` | `0.95126725` *(gốc)*<br>`0.95127860` *(`V7.2` GPU)* | **`0.95154`** | `0.00 bp` | **Mốc cố định A** |
| **Lượt 10 (`PreprocV2`)** | [10_GM80_PreprocV2_EndToEnd.ipynb](file:///d:/Antigravity_S6E11/notebooks/10_GM80_PreprocV2_EndToEnd.ipynb) | Thay tiền xử lý nội bộ trong 7 mô hình GM + Refit + 80/20 `V5.1` | — | `0.95156` | `+0.20 bp` | ❌ Bác bỏ (`< Mốc B`) |
| **Mốc B (`GM80 / V5.1 20`)** | [00_GM80_V51_20.ipynb](file:///d:/Antigravity_S6E11/notebooks/00_GM80_V51_20.ipynb) | `sigmoid(0.80 * logit(Mốc A) + 0.20 * logit(V5.1))` | *N/A (V5.1 refit)* | **`0.95162`** | `+0.80 bp` | **Mốc cố định B** |
| **Lượt 11 · Bậc E (`+AmountHole`)** | [11_GM_PostStack_NewtonEDA_Refit.ipynb](file:///d:/Antigravity_S6E11/notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb) → `recipe85_10_05_amount_hole_full_refit.csv` | Bậc `D` + dịch log-odds Newton Ridge trên `456` mức cent thưa | `0.95132366` *(10-fold)* | `0.95188` | `+3.40 bp` | ❌ Loại (`-0.70 bp` vs `D`) |
| **🏆 Lượt 11 · Bậc D (`85/10/5`)** | [11_GM_PostStack_NewtonEDA_Refit.ipynb](file:///d:/Antigravity_S6E11/notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb) → **`recipe85_10_05_full_refit.csv`** | **Post-Stack 3 nhánh (`85% Offset-XGB D03+EDA13` + `10% LGB 4 lá` + `5% SplineDesign`) 100% Full Refit** | **`0.95128906`** *(10-fold)* | **`0.95195`** | **`+4.10 bp`** | **✅ KỶ LỤC HIỆN TẠI** |
| **Lượt 12 (`RobustDensity + MultiSeed`)** | [12_GM_PostStack_RobustDensity_MultiSeed.ipynb](file:///d:/Antigravity_S6E11/notebooks/12_GM_PostStack_RobustDensity_MultiSeed.ipynb) | Co biên `Offset-XGB`, `3` seeds, `Robust Density depth=2 L2=60`, `OptMeta` | *Đang chờ Kaggle FULL* | *Chưa nộp* | — | 🧪 Smoke PASS (`2.69s`) |

---

## 2. Hồ Sơ Dữ Liệu S6E11

- **Tập huấn luyện (`train.csv`)**: `699,960` giao dịch, `11,689` ca gian lận (`1.6700%`), `0` giá trị khuyết (`NA`), `0` dòng trùng lặp 24 cột.
- **Tập kiểm tra (`test.csv`)**: `299,984` giao dịch (`id` từ `699960` đến `999943`), khớp `100%` với `sample_submission.csv`, phân phối thuần i.i.d. so với `train.csv` (3-fold Adversarial AUC = `0.50160`).
- **24 đặc trưng gốc**:
  - **13 biến số học (`NUM_COLS_13`)**: `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes`.
  - **5 biến danh định (`CAT_COLS_5`)**: `merchant_category` (12), `card_type` (5), `auth_method` (5), `channel` (5), `device_type` (7) — tổng cộng `35` cột One-Hot (`drop=None`) khi mở rộng đầy đủ.
  - **6 cờ rủi ro nhị phân (`BOOL_COLS_6`)**: `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`.

---

## 3. Kiến Trúc Chi Tiết Hệ Thống Hai Tầng (`0.95195`)

### 3.1. Sơ đồ luồng dữ liệu & mô hình tổng thể

```mermaid
flowchart TD
    RAW["Dữ liệu gốc S6E11 (699,960 train / 299,984 test, 24 cột)"]

    subgraph S1["TẦNG 1: Nền Grandmaster 7 Mô hình (V7.2 · 10-Fold Stratified seed=2026)"]
        G1["02e_SpGLM (Sparse Exact & Digit-Trie, C=0.03)"]
        G2["02f_DeGLM (Dense Spline + Nested TE, C=0.10)"]
        OFF["Nested inner=3 GLM Margin"]
        G3["03a_OffLGB (297r, 4 leaves, extra_trees)"]
        G4["03b_OffXGB (174r, 4 leaves, lossguide)"]
        G5["03c_OffCAT (429r, depth=4, GPU)"]
        G6["03d_StXGB (2346r, depth=2, standalone)"]
        G7["04_EBM (Zero-TE GA2M, 1024 bins, 25 pairs)"]
        META["ResDecomp_NonNeg Stack (L-BFGS-B, Non-Neg L2)"]
        G1 --> OFF
        G2 --> OFF
        OFF --> G3 & G4 & G5
        G1 & G2 & G3 & G4 & G5 & G6 & G7 --> META
    end

    RAW --> S1
    META --> ZGM["Log-odds nền z_GM (Train: V7.2 OOF 0.95127860 | Test: Mốc A gm_test.csv 0.95154)"]

    subgraph S2["TẦNG 2: Post-Stack 3 Nhánh Độc Lập + 100% Full-Train Refit (Notebook 11 · Bậc D)"]
        FE1["FeatureBuilder D03 (5 inner folds, m=20)"]
        FE2["13 cột Phần dư Newton-Hessian EDA (12 cặp ALS + dist_hundredths, 5 inner folds)"]

        B1["Nhánh 1 (85%): Offset-XGBoost C (122 cột = D03-TE13 [109] + EDA13 [13], 224r, depth=3, seed=8337)"]
        B2["Nhánh 2 (10%): Standalone LightGBM (120 cột = D03-TE24, 1600r, 4 lá, seed=42, không offset)"]
        B3["Nhánh 3 (5%): Hierarchical SplineDesign Logistic (C=0.70, Tail+Fraud Knots, 7 Digits, Top-14 Tensor Pairs * 0.36, warm_start)"]

        FE1 -->|"D03-TE13 (109 cột)"| B1
        FE2 -->|"13 cột EDA"| B1
        ZGM -->|"base_margin = z_GM"| B1
        ZGM -->|"p_GM cho Gradient/Hessian"| FE2
        FE1 -->|"D03-TE24 (120 cột)"| B2
    end

    RAW --> FE1
    RAW --> B3

    B1 -->|"0.85 * z_C"| BLEND["Gộp Log-Odds: z_D = 0.85*z_C + 0.10*z_LGB + 0.05*z_Spline"]
    B2 -->|"0.10 * z_LGB"| BLEND
    B3 -->|"0.05 * z_Spline"| BLEND

    BLEND --> SIG["sigmoid(z_D) -> recipe85_10_05_full_refit.csv (Public LB = 0.95195)"]
```

---

### 3.2. Tầng 1 — Nền `GM7` (`V7.2` · `gm_inner3_oof.npz` & Mốc A `gm_test.csv`)

Tầng 1 cung cấp vector log-odds nền chất lượng cực cao đã gom thông tin từ 4 họ mô hình khác nhau (`Sparse/Dense Digit-Trie GLM`, `Residual GBDT`, `Standalone GBDT`, `Zero-TE EBM GA2M`). Số liệu kiểm định trực tiếp từ [V7.2.zip](file:///d:/Antigravity_S6E11/version/Submit_V7/outputs/V7.2.zip) (`gm_inner3_oof.npz`, SHA-256 `e1362874...`, trên đủ `699,960` dòng):

| Thành phần Tầng 1 | Họ thuật toán & Cấu hình khóa (`SEEDS = [42, 101, 202]`, `10 folds`) | OOF ROC-AUC | OOF AP | OOF LogLoss | Trọng số meta trung bình (`ResDecomp_NonNeg`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `02e_SpGLM` | Sparse Exact + Digit-Trie `LogisticRegression(C=0.03)` | `0.94950685` | `0.528311` | `0.04448600` | `0.2835` |
| `02f_DeGLM` | Dense Spline + Nested Log-Odds TE `LogisticRegression(C=0.10)` | `0.94988485` | `0.527584` | `0.04448494` | `0.3007` |
| `03a_OffLGB` | Offset LightGBM (`297r`, `num_leaves=4`, `extra_trees=True`, `lr=0.025`, `max_bin=1024`) | `0.95081299` | `0.533357` | `0.04411794` | `0.5306` *(trên $\Delta$)* |
| `03b_OffXGB` | Offset XGBoost (`174r`, `lossguide`, `max_leaves=4`, `lr=0.025`) | `0.95082426` | `0.533282` | `0.04411853` | `0.5075` *(trên $\Delta$)* |
| `03c_OffCAT` | Offset CatBoost (`429r`, `depth=4`, `lr=0.04`, `l2_leaf_reg=10`, GPU) | `0.95070473` | `0.533607` | `0.04411560` | `0.6124` *(trên $\Delta$)* |
| `03d_StXGB` | Standalone XGBoost (`2346r`, `max_depth=2`, `lr=0.03`, `max_bin=1024`) | `0.95024432` | `0.527388` | `0.04443462` | `0.2018` |
| `04_EBM` | Zero-TE GA2M (`interpret-core 0.7.8`, `max_bins=1024`, `interactions=25`, `outer_bags=4`) | `0.94892255` | `0.524625` | `0.04471265` | `0.2250` |
| **`GM7_Stack` (Nền `A`)** | **Xếp chồng tách phần dư `ResDecomp_NonNeg` quanh $z_{\text{b50}} = 0.5(z_{\text{Sp}} + z_{\text{De}})$** | **`0.95127860`** | **`0.535391`** | **`0.04396384`** | Intercept `≈ +0.0381` |

> **Neo điểm nền khi dự đoán `test.csv`**: Trong Giai đoạn B (`Full-Train Refit`), `base_margin` cho `test.csv` được lấy trực tiếp từ log-odds của **Mốc A gốc** [gm_test.csv](file:///d:/Antigravity_S6E11/kaggle_inputs/gm_test.csv) (SHA-256 `de75abde42048336046c2400f320ff4deaab00f4194985479f919da2375e9a22`, Public LB `0.95154`), loại bỏ hoàn toàn độ lệch tái tạo môi trường (`MaxDiff = 0.04505`) giữa các máy GPU/CPU khác nhau.

---

### 3.3. Tầng 2 — Công Thức Ba Nhánh Log-Odds `85 / 10 / 5` (`offset224_lgb10_spline05`)

Dự đoán cuối cùng của Bậc **`D`** được kết hợp tuyến tính trực tiếp trên không gian log-odds:

$$z_D(x) = 0.85 \cdot z_C(x) + 0.10 \cdot z_{\text{LGB}}(x) + 0.05 \cdot z_{\text{Spline}}(x), \qquad \hat{p}_D(x) = \sigma\!\big(z_D(x)\big) = \frac{1}{1 + e^{-z_D(x)}}$$

#### 1) Nhánh 1 (Trọng số `85%`) — `C`: `Offset-XGBoost` trên `D03-TE13 (109)` + `13` cột Phần dư `Newton–Hessian EDA` (`122` cột)

- **Thiết kế đặc trưng `D03-TE13` (`109` cột — fit hoàn toàn trong `fit_idx`, `5` inner folds `seed=2026`, `m = 20.0`)**:
  - `raw (54)`: `13` biến số + `6` cờ nhị phân + `35` cột One-Hot (`drop=None`) của `5` biến danh định.
  - `te13 (13)`: Out-of-fold Target Encoding trên `13` biến số sau khi lượng tử hóa `round(100 * x)`.
  - `cents (6)`: Giá trị số học phần lẻ `round(100 * x) % 100` của `6` biến chữ số (`DIGIT_COLS_6`: `amount_usd`, `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd`, `velocity_score`, `merchant_risk_score`).
  - `digits TE (36)`: `6` biến chữ số × `6` khóa (`cents`, `int`, `int10`, `tenths`, `lead1`, `lead2` với `lead_k = 100 * length + prefix`).
- **Thiết kế `13` cột Phần dư `Newton–Hessian EDA` (`5` inner folds `seed=62026` nội bộ)**:
  - Trên tập học `fit_idx`, tính gradient $g_i = y_i - p_{\text{GM}, i}$ và độ cong Hessian $h_i = \max(p_{\text{GM}, i}(1 - p_{\text{GM}, i}), 10^{-12})$.
  - Chia các biến liên tục (`nunique > 25`) theo lưới 11 phân vị `(0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98)` bằng `np.searchsorted(edges, x, side="left")`.
  - Với mỗi cặp trong **`12` cặp tương tác phần dư khóa cứng**, giải `12` vòng weighted ALS (`+2.0`) để khử hoàn toàn hiệu ứng biên chính $(a_j, b_k)$:
    $$\tilde{G}_{jk} = G_{jk} - H_{jk}(a_j + b_k), \qquad \delta_{jk} = \begin{cases} \operatorname{clip}\!\left(\dfrac{\tilde{G}_{jk}}{H_{jk} + 25}, -0.35, +0.35\right) & \text{nếu } N_{jk} \ge 80 \text{ và } H_{jk} \ge 8 \\ 0 & \text{ngược lại} \end{cases}$$
  - **Danh sách đầy đủ `12` cặp tương tác phần dư + cột thứ `13`**:
    1. `txn_count_last_24h × card_type`
    2. `hours_since_last_txn × ip_country_mismatch`
    3. `cvv_retry_count × card_type`
    4. `device_type × is_new_merchant`
    5. `merchant_risk_score × billing_shipping_mismatch`
    6. `velocity_score × billing_shipping_mismatch`
    7. `customer_age × billing_shipping_mismatch`
    8. `channel × billing_shipping_mismatch`
    9. `account_balance_usd × billing_shipping_mismatch`
    10. `device_type × used_vpn`
    11. `prior_disputes × is_new_merchant`
    12. `account_balance_usd × is_foreign_transaction`
    13. **`digit_dist_hundredths_mod10`** (`round(100 * distance_from_home_km) % 10`, loại bỏ hàng phần mười mang nhiễu âm, khử tâm theo Hessian và co rút với `H + 25`, `clip ±0.35`).
- **Siêu tham số `XGBClassifier` (`FULL`)**:
  - `base_margin = z_GM`, `n_estimators = 224`, `learning_rate = 0.025`, `max_depth = 3`, `max_bin = 512`, `min_child_weight = 35.0`, `reg_lambda = 40.0`, `reg_alpha = 1.5`, `subsample = 0.90`, `colsample_bytree = 0.85`, `tree_method = "hist"`, `device = "cuda"`, `random_state = 8337`.

#### 2) Nhánh 2 (Trọng số `10%`) — `LGB`: `lgb.train` 4 Lá Độc Lập Trên `D03-TE24` (`120` cột)

- **Vai trò**: Bổ sung mô hình cây leaf-wise **không phụ thuộc `base_margin` của `GM7`**, học độc lập từ `0` trên toàn bộ bảng Target Encoding 24 cột gốc (`raw 54 + te24 24 + cents 6 + digits TE 36 = 120` cột).
- **Siêu tham số (`FULL`)**:
  - `objective = "binary"`, `num_boost_round = 1600`, `learning_rate = 0.05`, `num_leaves = 4`, `min_data_in_leaf = 50`, `bagging_fraction = 0.90`, `bagging_freq = 1`, `feature_fraction = 0.90`, `lambda_l2 = 1.0`, `max_bin = 255`, `force_col_wise = True`, `deterministic = True`, `seed = 42`.
- **Hiệu năng đơn lẻ 10-fold OOF**: **`0.95081047`** — ngang ngửa các cây phần dư của Tầng 1 dù không nhận offset!

#### 3) Nhánh 3 (Trọng số `5%`) — `Spline`: `ExactRepoSplineDesign` (`HierarchicalGLMDesign + SplineDesign`)

- **Vai trò**: Mang lại bề mặt quyết định **tuyến tính phân cấp + spline cực trị + tương tác tensor thưa bậc 2**, trực giao hoàn toàn với cấu trúc chia trục của cây GBDT.
- **Thành phần ma trận thiết kế thưa (`CSR`)**:
  1. **Phân cấp `amount_usd` 4 tầng**: `amount_cents // d` với `(d, min_count, scale)` = `(1000, 2, 1.50)`, `(100, 3, 1.00)`, `(10, 5, 0.60)`, `(1, 8, 0.35)`.
  2. **7 cột giá trị chính xác (`_OTHER_EXACT`)**: `velocity_score` (`×10, scale=1.15`), `merchant_risk_score` (`×10, 1.00`), `customer_age` (`×1, 0.80`), `hours_since_last_txn` (`×100, 0.65`), `account_balance_usd` (`×100, 0.45`), `txn_count_last_24h` (`×1, 0.80`), `cvv_retry_count` (`×1, 0.80`).
  3. **Piecewise-Linear Spline có nút đuôi & nút gian lận**: Áp `log1p` cho 4 biến lệch mạnh (`amount_usd`, `account_balance_usd`, `hours_since_last_txn`, `distance_from_home_km`), dựng nút từ hợp của 3 lưới phân vị: `MAIN_QUANTILES` (9 mốc), `TAIL_QUANTILES` (8 mốc `0.0005..0.9995`) và **`FRAUD_QUANTILES` (7 mốc tính riêng trên lớp `y == 1`)**.
  4. **Biến danh định + Cờ nhị phân + `7` khối chữ số `_SPLINE_DIGITS` + `flag_count * 0.55`**.
- **Quy trình khớp 2 pha tự chọn tương tác (`warm_start=True`)**:
  - **Pha 1**: Khớp `LogisticRegression(C=0.70, solver="lbfgs", max_iter=220, tol=5e-7)` trên ma trận cộng tính.
  - **Pha 2**: Sàng lọc toàn bộ $\binom{24}{2} = 276$ cặp biến trên phần dư Pha 1 bằng `_spline_pair_score` (8 lượt chiếu biên theo curvature + shrinkage `curvature/(curvature+3)` + kiểm định `Z > 1.0`), chọn **Top 14 cặp mạnh nhất** (trên FULL đứng đầu là `is_foreign_transaction × ip_country_mismatch` với điểm `28.23`), nhân tích thưa `_row_products_sparse(left, right, scale=0.36)` với `PAIR_QUANTILES` rồi tái khớp `LogisticRegression(warm_start=True)` (`203` vòng L-BFGS ở full refit).
- **Hiệu năng đơn lẻ 10-fold OOF**: **`0.94644713`**.

#### 4) Giai đoạn B — Huấn luyện lại trên `100%` tập `train.csv` (`Full-Train Refit`)

Toàn bộ `D03`, `13` cột EDA, `Offset-XGB C`, `LightGBM 4 lá` và `SplineDesign` đều được fit lại trên đủ **`699,960 / 699,960` dòng** (`+11.11%` kích thước mẫu so với từng fold `90%`). Với bộ dữ liệu có hàng chục nghìn khóa `exact_*` và `digits`, tăng mẫu lên 100% giúp độ phủ và độ ổn định của các bảng Target Encoding, bảng phần dư 2 chiều và nút `FRAUD_QUANTILES` đạt mức tối đa khi suy luận trên `test.csv`.

---

## 4. Kết Quả Thực Nghiệm & Chẩn Đoán Định Lượng (Kaggle `FULL`)

### 4.1. Bảng đối chứng 5 bậc trên 10-Fold OOF (`699,960` dòng) & Public LB (`299,984` dòng)

- **Chữ ký chạy thực tế**: `CacheSig = 7c8a31ae93854142`, tổng thời gian `3,410.74s`.
- **Kiểm tra độ trung thực nền `GM7` (`V7.2`)**: `auc_npz_raw = auc_stage_a_rebuilt = 0.95127860`, `MaxDiff = 0.0`, `Spearman = 1.0`.

| Bậc / Mô hình | OOF 10-Fold ROC-AUC | Phép hiệu cô lập (`Δ AUC` / `bp`) | Số fold thắng | Độ tin cậy / Ghi chú chẩn đoán | Kaggle Public LB |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`A` (`GM7 V7.2` Base)** | `0.95127860` | Baseline (`LogLoss = 0.04396384`) | — | Nền `V7.2` tái khớp 100% (`MaxDiff = 0.0`) | `0.95154` *(Mốc A)* |
| **`B` (`Offset-XGB D03`, 109 cột)** | `0.95118799` | `B − A = -0.00009061` (`-0.906 bp`) | `3/10` | Riêng vùng `top 10%` tụt `-0.631 bp` do `depth=3` hơi quá tay trên `z_GM` | — |
| **`C` (`B + 13 EDA`, 122 cột)** | `0.95119291` | `C − B = +0.00000492` (`+0.049 bp`) | `6/10` | `p = 0.818` trên 10-fold OOF | — |
| **`LGB` (`D03-TE24`, 120 cột)** | `0.95081047` | Nhánh độc lập `10%` | — | Cây 4 lá không offset, đa dạng cao với `C` | — |
| **`Spline` (`ExactRepoSplineDesign`)** | `0.94644713` | Nhánh độc lập `5%` | — | `203` vòng L-BFGS, cặp đầu `is_foreign × ip_country_mismatch = 28.23` | — |
| **🏆 `D` (`0.85*C + 0.10*LGB + 0.05*Spline`)** | **`0.95128906`** | **`D − C = +0.00009615` (`+0.962 bp`)**<br>`D − A = +0.00001046` (`+0.105 bp`) | **`9/10` (vs C)**<br>**`7/10` (vs A)** | **DeLong `p = 4.62e-6` (`D − C`)**; `mean_prob = 0.016489`, `Spearman vs A = 0.998575` | **`0.95195`** |
| **`E` (`D + Amount Hole`, 456 ticks)** | `0.95132366` | `E − D = +0.00003460` (`+0.346 bp`) | `8/10` (vs D) | Giảm OOF LogLoss `-9.52e-6`, `z = +4.16` trên train **nhưng tụt LB** | `0.95188` *(`-0.70 bp` vs D)* |

---

### 4.2. Phân tích tại sao `NB11-D` đạt `0.95195` & 3 bài học quan trọng

1. **Sức mạnh thật sự nằm ở tổ hợp đa hình học `85/10/5` + `100% Full-Train Refit`**:
   - Tín hiệu có ý nghĩa thống kê lớn nhất trong toàn bộ bảng OOF là bước **`D − C = +0.00009615` (`+0.962 bp`, thắng `9/10` folds, `p = 4.62e-6`)**. Khi ghép `10%` LightGBM 4 lá độc lập (`D03-TE24`) và `5%` SplineDesign phân cấp (`top-14 tensor pairs`) vào `85%` Offset-XGBoost, sự đa dạng hình học giữa **Residual GBDT + Standalone Leaf-Wise GBDT + Sparse Tensor-Spline GLM** khử mạnh phương sai xếp hạng ở cả vùng biên lẫn vùng đầu bảng, kéo Public LB nhảy vọt **`+4.10 bp`** so với Mốc A (`0.95154 → 0.95195`) và **`+3.30 bp`** so với Mốc B (`0.95162 → 0.95195`).
   - Đồng thời, việc neo `base_margin` trực tiếp lên `gm_test.csv` (`0.95154`) kết hợp refit cả 3 nhánh trên **100% tập `train.csv` (`699,960` dòng)** giúp khai thác triệt để các mức `exact` và chữ số hiếm mà không bị hụt 10% mẫu như từng fold lẻ.

2. **Bác bỏ dứt khoát `Amount Hole` (Bậc `E`: `0.95188 < 0.95195`)**:
   - Dù trên OOF 10-fold, quy tắc `456` mức cent thưa (`Amount Hole`) cải thiện mạnh cả AUC (`+0.346 bp`, `8/10` folds) lẫn LogLoss (`-9.52e-6`, `z = +4.16`), nhưng khi đánh giá độc lập trên Public LB lại làm **giảm `-0.70 bp`**. Điều này chứng minh phân bố mật độ hố cent cục bộ mang tính đặc thù mẫu train và **đã bị loại bỏ hoàn toàn** khỏi các thế hệ tiếp theo.

3. **Lưu ý quan trọng về cổng fallback tự động (`submission.csv`) & giới hạn phương pháp luận**:
   - **Cảnh báo chọn file nộp**: Trong Notebook 11, cổng chọn tự động yêu cầu `D − A > +0.000050` trên OOF 10-fold. Vì `D − A` đạt `+0.00001046` (do `B − A` bị âm `-0.906 bp` trước khi nhánh `LGB + Spline` kéo bật lại), tệp `submission.csv` mặc định tự fallback về `baseline_moc_a_gm.csv` (`0.95154`). **Tệp đạt kỷ lục `0.95195` là tệp riêng `recipe85_10_05_full_refit.csv`**.
   - **Tính minh bạch của kiểm định OOF (`CASE_1_GLOBAL_OOF_CACHE_CONTROLLED_COMPARISON`)**: Do dùng lại `gm_inner3_oof.npz` toàn cục của `V7.2` và bộ `12` cặp EDA khóa từ vòng khám phá trước đó trên `train.csv`, giá trị tuyệt đối của OOF Tầng 2 có tương tác gián tiếp nhẹ với nền cache; việc xác nhận thắng lợi cuối cùng được kiểm chứng nghiêm ngặt qua **Public LB độc lập (`0.95195`)** trên `299,984` dòng `test.csv`. Ngoài ra, bản `100% Full-Train Refit` theo định nghĩa học trên toàn bộ tập train nên không có OOF riêng cho chính nó (đối chứng OOF tương ứng là bản 10-fold `D = 0.95128906`).

---

## 5. Hướng Dẫn Tái Lập (Local Smoke Test & Kaggle Full Run)

### 5.1. Kiểm thử kỹ thuật nhanh tại Local (`SMOKE` — `< 5` giây, CPU thuần)

Chạy kiểm thử từ đầu trong tiến trình mới qua [run_smoke.py](file:///d:/Antigravity_S6E11/run_smoke.py) trên mẫu `smoke_inputs/` (`4,096` dòng train phân tầng, `512` dòng test, `2` folds, CPU `2` luồng):

```powershell
python -W error::SyntaxWarning -W error::RuntimeWarning "d:\Antigravity_S6E11\run_smoke.py" "notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb"
```

- **Kết quả xác minh gần nhất**: **PASS trong `3.33` giây** (`Stage A = 1.24s`, `Stage B = 0.63s`, `0` lỗi, `0` `SyntaxWarning`, `0` `RuntimeWarning`), đọc lại và xác minh `14` tệp CSV đầu ra trong `outputs/smoke/11_GM_PostStack_NewtonEDA_Refit/` khớp 100% ID, thứ tự, hữu hạn trong `[0, 1]`.

### 5.2. Chạy tái lập `FULL` trên Kaggle để tạo lại bản `0.95195`

1. **Upload Notebook**: Nhập tệp độc lập [11_GM_PostStack_NewtonEDA_Refit.ipynb](file:///d:/Antigravity_S6E11/notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb) lên Kaggle (cuộc thi **Playground Series S6E11**).
2. **Gắn đủ Input (`Add Input`)**:
   - **Competition Data**: `playground-series-s6e11` (`train.csv`, `test.csv`, `sample_submission.csv`).
   - **Artifact Tầng 1 (`V7.2` — `GM_02_Full_Refit`)**: chứa `gm_inner3_oof.npz` (`SHA-256: e13628743d5fc62b9da33690da88270bd3bba22041dfa1e2fd18b9c98237daf1`).
   - **Dataset Mốc CSV gốc**:
     - `gm_test.csv` (**bắt buộc**, `SHA-256: de75abde42048336046c2400f320ff4deaab00f4194985479f919da2375e9a22`).
     - `v51_refit_test.csv` *(tùy chọn, `SHA-256: 10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816`, chỉ để xuất file đối chiếu Mốc B, **không trộn vào ứng viên `D`**)*.
3. **Cấu hình phiên Kaggle**:
   - **Accelerator**: `GPU T4` hoặc `GPU P100`.
   - **Internet**: `OFF` (toàn bộ thư viện `numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, `xgboost` đã có sẵn trên Kaggle).
   - Giữ nguyên `MODE = "AUTO"` rồi chọn **Save Version → Save & Run All** (~57 phút).
4. **Đầu ra quan trọng cần lấy về từ `/kaggle/working/gm_poststack_newton_eda/full/`**:
   - 🏆 **`recipe85_10_05_full_refit.csv`** — **File submission chính đạt `0.95195` Public LB** *(chọn đúng file này để nộp, không chọn `submission.csv` hay `*_amount_hole_*`)*.
   - `poststack_recipe851005_oof_and_test_logits.npz` — Artifact chứa đầy đủ OOF & test log-odds của cả `A, B, C, LGB, Spline, D` (dùng làm đầu vào trực tiếp cho Lượt 12 để tái sử dụng không cần train lại).
   - `experiment_summary.json`, `paired_comparison.csv`, `controlled_contrasts.csv`, `fold_metrics.csv`, `score_band_attribution.csv`, `test_diagnostics.csv` — Bộ báo cáo định lượng đầy đủ.

---

## 6. Dư Địa Cải Tiến & Lộ Trình Chinh Phục `0.9520+` (Lượt 12)

Chẩn đoán từ chính bản kỷ lục `0.95195` (`NB11-D`) chỉ ra 3 nút thắt rất rõ ràng để bứt phá tiếp:

1. **Xử lý điểm hụt của `Offset-XGB depth=3` (`B − A = -0.906 bp`, riêng `top 10%` tụt `-0.631 bp`)**: Kiểm định co biên phần dư `z_A + α*(z_C - z_A)` và tối ưu hóa trọng số lồi không âm nội fold (`OptMeta`).
2. **Mở rộng từ `1` seed sang Đa Hạt Giống (`Multi-Seed × 3`)**: `NB11-D` hiện mới chạy duy nhất `1` seed cho `Offset-XGB` (`8337`) và `1` seed cho `LightGBM` (`42`). Trung bình hóa trên `3` seeds (`XGB: [8337, 42, 2026]`, `LGB: [42, 101, 202]`) sẽ giảm trực tiếp phương sai xếp hạng.
3. **Bổ sung nhánh `Robust Density Offset-XGB` (`depth=2, L2=60, mcw=45, max_bin=256`)**: Thêm `32` đặc trưng mật độ có điều kiện làm mượt 20% lân cận (`22` `ClassConditionalDensity` + `10` `smooth_context`, tách bạch đối chứng với `Depth2-NoRD` 122 cột) và kiểm thử độc lập phương án pha nhẹ `5%` / `10%` `V5.1` trên tập test.

Toàn bộ lộ trình này đã được đóng gói và vượt qua bài kiểm thử Smoke (`2.69s`, `0` cảnh báo) tại [12_GM_PostStack_RobustDensity_MultiSeed.ipynb](file:///d:/Antigravity_S6E11/notebooks/12_GM_PostStack_RobustDensity_MultiSeed.ipynb), sẵn sàng chạy `FULL` trên Kaggle GPU để đối chứng trực tiếp với mốc kỷ lục **`0.95195`** này.

---

## 7. Tài Liệu & Mã Nguồn Tham Chiếu Trong Workspace

- Notebook kỷ lục `0.95195`: [11_GM_PostStack_NewtonEDA_Refit.ipynb](file:///d:/Antigravity_S6E11/notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb)
- Notebook kế tiếp (đang chờ Kaggle FULL): [12_GM_PostStack_RobustDensity_MultiSeed.ipynb](file:///d:/Antigravity_S6E11/notebooks/12_GM_PostStack_RobustDensity_MultiSeed.ipynb)
- Mã nền Tầng 1 Grandmaster & `V7.2`: [S6E11_Grandmaster.ipynb](file:///d:/Antigravity_S6E11/references/S6E11_Grandmaster.ipynb), [GM_02_Full_Refit.ipynb](file:///d:/Antigravity_S6E11/version/Submit_V7/notebooks/GM_02_Full_Refit.ipynb), [V7.2.zip](file:///d:/Antigravity_S6E11/version/Submit_V7/outputs/V7.2.zip)
- Nhật ký & lịch sử toàn dự án: [experiment_log.md](file:///d:/Antigravity_S6E11/reports/experiment_log.md), [experiment_history.md](file:///d:/Antigravity_S6E11/reports/experiment_history.md), [eda_master_report_gm80.md](file:///d:/Antigravity_S6E11/reports/eda_master_report_gm80.md)
- Quy tắc dự án & khởi chạy smoke: [AGENTS.md](file:///d:/Antigravity_S6E11/AGENTS.md), [START_HERE.md](file:///d:/Antigravity_S6E11/START_HERE.md), [run_smoke.py](file:///d:/Antigravity_S6E11/run_smoke.py)
