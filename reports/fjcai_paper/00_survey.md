# Khảo sát Toàn diện Dự án Kaggle S6E11 (`00_survey.md`)

Tài liệu này tổng hợp kết quả khảo sát hiện trạng toàn bộ repository `Antigravity_S6E11` trước khi biên soạn bài báo khoa học theo template FJCAI 2027. Mọi số liệu dưới đây đều trích xuất trực tiếp từ dữ liệu gốc, notebook, file log và kết quả audit trong repo; các thông tin không có trong repo được đánh dấu rõ là `Chưa báo` hoặc `Thiếu dữ liệu`.

---

## 1. Mô tả bài toán, dữ liệu và metric

- **Cuộc thi & bài toán**: Kaggle Playground Series Season 6, Episode 11 (`playground-series-s6e11`) — *Predicting Credit Card Fraud* (Phát hiện gian lận thẻ tín dụng), bài toán phân loại nhị phân (`is_fraud` $\in \{0, 1\}$).
- **Metric đánh giá chính**: **ROC-AUC** (quy ước đơn vị đo chênh lệch trong dự án: `1 bp = 0.0001 AUC`, `1 ppm = 0.000001 AUC`). Các chỉ số phụ được theo dõi trong kiểm toán gồm `LogLoss`, `Average Precision (AP)` và `Brier Score`.
- **Kích thước & tính toàn vẹn dữ liệu** (đối chiếu trực tiếp trên `data/train.csv`, `data/test.csv`, `data/sample_submission.csv` và `reports/eda_master_report_gm80.md`):
  - **Tập huấn luyện (`train.csv`)**: `699,960` dòng (`id` từ `0` đến `699,959`), `26` cột (`id`, `24` đặc trưng đầu vào, nhãn `is_fraud`), `0` giá trị khuyết (`NA`), `0` giá trị âm, `0` dòng trùng khớp toàn bộ 24 cột (có `40,375` dòng trùng hồ sơ thẻ 5 cột).
  - **Mất cân bằng lớp mạnh**: `11,689` ca gian lận dương tính (`1.6700%`) và `688,271` giao dịch hợp lệ âm tính (`98.3300%`), tỷ lệ âm/dương xấp xỉ `58.88 : 1`.
  - **Tập kiểm tra (`test.csv`)**: `299,984` dòng (`id` từ `699,960` đến `999,943`), `25` cột, `0` giá trị khuyết, ID khớp 100% thứ tự `sample_submission.csv`.
  - **Phân phối Train–Test & tính i.i.d.**: Kiểm định 3-fold Adversarial Validation đạt `AUC = 0.50160` (thuần i.i.d.); biến `id` phân bố ngẫu nhiên không có tự tương quan chuỗi ($\chi^2$ theo 10 deciles $p = 0.4054$, tự tương quan bậc 1 $r = -0.00089$).
- **Cấu trúc 24 đặc trưng gốc**:
  - **13 biến số học**:
    - 4 biến thực 2 chữ số thập phân: `amount_usd` (13,387 mức; skew `+7.00`), `account_balance_usd` (43,317 mức; skew `+14.44`), `hours_since_last_txn` (3,633 mức; skew `+1.82`), `distance_from_home_km` (4,365 mức; skew `+1.06`).
    - 2 biến thực 1 chữ số thập phân: `velocity_score` (666 mức; đơn biến AUC `0.7108`), `merchant_risk_score` (950 mức; đơn biến AUC `0.7489`).
    - 7 biến nguyên: `txn_count_last_24h` (`0..11`), `card_age_months` (`25..73`), `customer_age` (`18..81`), `cvv_retry_count` (`0..3`, đơn biến AUC `0.7081`), `time_of_day_hour` (`0..23`), `day_of_week` (`0..6`), `prior_disputes` (`0..4`).
  - **5 biến danh định (`CAT_COLS`)**: `merchant_category` (12 mức), `card_type` (5 mức mạng lưới thẻ: Visa, Mastercard, Amex, RuPay, Discover), `auth_method` (5 mức), `channel` (5 mức), `device_type` (7 mức).
  - **6 cờ rủi ro nhị phân (`BOOL_COLS`)**: `ip_country_mismatch` (tỷ lệ gian lận `22.25%` = `13.32x`), `is_ai_generated_scam_attempt` (`20.89%` = `12.51x`), `billing_shipping_mismatch` (`17.57%` = `10.52x`), `is_foreign_transaction` (`17.28%` = `10.35x`), `used_vpn` (`8.17%` = `4.89x`), `is_new_merchant` (`5.55%` = `3.32x`).
- **Đặc tính dữ liệu bảng tổng hợp (Synthetic Tabular) & bài toán "Clean / Stealth Frauds"**:
  - **Điểm khối biên (Zero-Inflation / Clamping)**: `velocity_score == 0.0` chiếm `48,499` dòng (`6.93%`) nhưng chỉ có `0.039%` gian lận; `merchant_risk_score == 0.0` (`0.23%`) có `0.00%` gian lận còn `== 100.0` (`216` dòng) có `12.50%`; `customer_age == 81` dồn trần `11,485` dòng (`2.47%` gian lận); `card_age_months` cắt sàn tại `25` tháng.
  - **Tín hiệu lượng tử hóa chữ số thập phân**: Phần lẻ `.49`/`.00`/`.99`, `cents`, `tenths`, `hundredths`, `lead1/2/3`, `mod100/1000` mang tín hiệu phân biệt mạnh; đặc biệt `distance_from_home_km` là mỏ tín hiệu bị bản Grandmaster gốc bỏ sót (`cents` $p = 6.54 \times 10^{-5}$ sau `GM7`).
  - **Chế độ gian lận ẩn cờ ("Clean / Stealth Frauds")**: Trong chẩn đoán OOF của `M` (`reports/64_Best_Version_Reanalysis_20261210.txt`), nhóm có cả 6 cờ boolean bằng 0 chiếm `33.1%` ca dương tính nhưng gây tới `67.1%` lỗi xếp hạng within-fold. Trong kiểm toán Mann–Whitney của `C68` (`outputs/champion94868_drive_audit_20261207/received/artifacts/notebook_run_summary.json`, thêm điều kiện `cvv_retry_count == 0` và `prior_disputes == 0`), nhóm `clean_regime` chiếm `13.36%` tổng số dương tính nhưng đóng góp `47.16%` tổng tổn thất AUC (`mean_fn_rank_loss_clean = 0.17223` so với `flagged = 0.02976`).

---

## 2. Hai mốc cố định ban đầu & hai đỉnh kết quả của dự án

Theo `AGENTS.md`, `reports/64_Best_Version_Reanalysis_20261210.txt`, `reports/40_NB37_FULL_Results_20261208.txt` và `reports/HANDOFF_S6E11_AFTER_NB26_20261130.md`:

| Phiên bản / Mốc | Tệp nguồn / Định danh (SHA-256 rút gọn) | OOF ROC-AUC (giao thức) | Public LB | Private LB | Ghi chú & trạng thái |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Mốc A (Grandmaster gốc)** | `kaggle_inputs/gm_test.csv` (`de75abde...`) | `0.95126725` *(gốc 10-fold)* | `0.95154` | Chưa báo | Mốc cố định A; tái lập `V7.2` GPU `0.95127860`, `V7.3` CPU `0.95129101` |
| **V5.1 Full Refit** | `kaggle_inputs/v51_refit_test.csv` (`10bb0a14...`) | *N/A (Full refit)* | `0.95123` | Chưa báo | 10 mô hình V3 (V3 OOF 5-fold `0.95107708`, Public `0.95092`) refit 100% train |
| **Mốc B (GM80 / V5.1-20)** | `notebooks/00_GM80_V51_20.ipynb` | *N/A (Test logit blend)* | `0.95162` | Chưa báo | `sigmoid(0.8 * logit(A) + 0.2 * logit(V5.1))` |
| **GLM Champion Layer-2** | `GLM/6E11_GM_L2_Champion_Final...` (`ee4d6807...`) | `0.95075292` *(Outer3 s2027)* | `0.95219` | Chưa báo | 6 nhánh (`24/24/14/20/2/16`) |
| **Final95237 Experimental** | `S6E11_Final_Results_95.237.zip` (`ebe92e9d...`) | `0.95087135` *(Outer3 s2027)* | `0.95237` | Chưa báo | AtomicSupport V2 + TripleSmooth L2=160 |
| **🏆 Đỉnh Public LB: NB24** | `outputs/24_local_risk/.../submission_nb24_public_095239.csv` (`aa8c00df...`) | `0.95089768` *(Outer3 s2027)* | **`0.95239`** | **`0.94828`** *(user báo 11/12)* | `LocalTargetRisk` (+20 basis smoother); sụt `-41.1 bp` khi sang Private LB |
| **Ultimate C61 gốc** | `outputs/ultimate_private_audit_20261204/drive_submission.csv` (`ab2e0550...`) | `0.951172` *(5-fold s42)* | `0.95158` | `0.94861` | 4 pillars, 70% full refit + 30% fold avg |
| **C68 cải tiến** | `outputs/37_mldl_blend/received_20261208/submission_c68_original.csv` (`8dc97054...`) | `0.951198` *(5-fold s42)* | `0.95163` | `0.94868` | 8 pillars; đây cũng là file `submission.csv` mặc định của NB37 |
| **ML/DL cũ của thành viên (M62)** | Chỉ còn notebook `S6E11_Ultimate_ML_DL_Grandmaster.ipynb` (`9de47ca5...`) | `0.951767` *(10-fold s2026)* | `0.95157` | `0.94862` | Mất CSV/trọng số cũ |
| **NB37 M_rebuilt** | `outputs/37_mldl_blend/received_20261208/submission_mldl_rebuilt.csv` (`dfc7168c...`) | `0.95177367` *(legacy metaCV)* | Chưa báo | Chưa báo | Tái huấn luyện M62 trên Kaggle T4; không gán `0.94862` cũ |
| **NB37 C68/M 75/25** | `outputs/37_mldl_blend/received_20261208/submission_c68_75_m25.csv` (`d1d00d85...`) | Chưa có OOF ghép | Chưa báo | `0.94880` | `+0.00012` so với C68 |
| **🏆 Đỉnh Private LB (Kiểm toán 08/12): NB37 C68/M 50/50** | `outputs/37_mldl_blend/received_20261208/submission_c68_50_m50.csv` (`fe29192b...`) | Chưa có OOF ghép | Chưa báo | **`0.94882`** | **`+0.00014` vs C68; `+0.00021` vs C61** — Kiểm toán đầy đủ trong repo (`reports/40`, `64`, `69`) |
| **🏆 Đỉnh Private & Public (Cập nhật 11/12): NB37** | Người dùng báo bổ sung trong chat (11/12/2026); chưa kèm CSV/SHA mới trong repo | Chưa có OOF ghép | **`0.95240`** | **`0.94893`** | `+0.00025` vs C68 Private; vượt `NB24` cả Public (`+1 ppm`) lẫn Private (`+6.5 bp`); `% TODO` xác nhận tệp/SHA |
| *(Tham khảo ngoài)* Stacking Recovery | `s6e11-stacking-recovery-private-0-94985.ipynb` (`57be0b92...`) | `0.952753` *(tác giả báo)* | `0.95309` | `0.94985` | 380 L1 (348 public) + 20 late submissions; thiếu CSV/OOF kiểm chứng |

---

## 3. Lịch sử tiến hóa toàn bộ các phiên bản và notebook (`V3–V7`, `NB00–NB44`)

### 3.1. Chuỗi nền tảng `version/` (`V4–V7`) và `references/`

| Nhánh | Notebook / File | Ý tưởng & Thay đổi chính | Giao thức | OOF ROC-AUC / $\Delta$ | Public LB | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **V3** | `V5.1.zip` (`submission_v3_fold_average.csv`) | Ensemble 10 mô hình (GLM/LGB/XGB/CAT), Platt + convex logit | 5-fold `seed=42`, 5 seeds | `0.95107708` | `0.95092` | Giữ làm nền V4–V6 |
| **V4.1** | `V4_1_Lead2_Ablation.ipynb` | Bỏ 4 cột `lead2_*` trong `B2` (`69 -> 65`) | 5-fold `seed=42`, 5 seeds | `0.95106075` (`-16.33 ppm`, `3/5`) | — | Bỏ |
| **V4.2** | `V4_2_Amount_Hierarchical_TE.ipynb` | EB phân cấp 2 tầng `exact -> lead2 -> global` cho `amount` trong `B2` | 5-fold `seed=42`, 5 seeds | `0.95107043` (`-6.65 ppm`, `3/5`) | — | Bỏ |
| **V4.3** | `V4_3_Merchant_Channel_GLM.ipynb` | Thêm cặp `merchant_category × channel` vào `A4` GLM | 5-fold `seed=42`, 5 seeds | `0.95107039` (`-6.69 ppm`, `2/5`) | — | Bỏ |
| **V4.4** | `V4_4_Nested_GLM_XGBoost.ipynb` | Đổi offset `C2` từ `A3` sang `A4` giàu digit/pair | 5-fold `seed=42`, 5 seeds | `0.95105158` (`-25.50 ppm`, `1/5`) | — | **Bỏ** (bài học không làm giàu offset của cây phần dư) |
| **V4.5** | `V4_5_Final_Confirmation.ipynb` | Cổng xác nhận `seed=137` | 5-fold `seed=137` | Không chạy | — | Bỏ qua (V4.1–4.4 fail) |
| **V5.1** | `references/V5_01_Full_Refit.ipynb` | Refit 10 mô hình V3 trên 100% train (`1.10×` rounds) | Full refit (`100%` train) | *N/A* | **`0.95123`** | **Giữ** (20% Mốc B) |
| **V5.2** | `V5_02_Residual_Interactions.ipynb` | Quét 276 cặp phần dư bằng `maxT` (99 perms) | 5-fold `seed=42` | `0.95107708` (`0/5` fold đạt `p<=0.05`) | — | Bỏ |
| **V5.3–V5.7** | `V5_03`..`V5_07` | Original data / Pairwise rank / EBM+ET / Fixed rounds / Confirm137 | 5-fold | Chưa chạy FULL | — | Không có output |
| **V6** | `V6_S6E11_EBM_Residual_Digit.ipynb` | `residual_std` (`+19.9 ppm`, `4/5`), `EBM` (`+17.6 ppm`), `EBM+Digit` | 5-fold `seed=42` | `0.95109701` (`residual_std`); `0.95110325` (`EBM+Digit`, `3/5`) | — | Chuyển sang nền 10-fold GM |
| **V7.2** | `GM_02_Full_Refit.ipynb` | Tái lập GM 7 mô hình (`inner=3`) + Full Refit + xuất cache | 10-fold `seed=2026`, 3 seeds | `0.95127860` | — | **Giữ** làm cache nền Tầng 1 |
| **V7.3** | `GM_03_Inner3_vs_Inner5.ipynb` | So `inner_offset_folds = 3` vs `5` trên GM7 | 10-fold `seed=2026`, 3 seeds | `0.95129101` (`inner3`) vs `0.95127991` (`inner5`), `2/10` | — | **Bỏ** `inner5` |

### 3.2. Chuỗi `notebooks/00` – `15` (Mở rộng Grandmaster & Post-Stack Layer-2)

| NB | Tên tệp / Nhánh | Ý tưởng chính | Giao thức | OOF ROC-AUC | Public LB | Trạng thái |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **00** | `00_GM80_V51_20.ipynb` | Đối chứng blend 80/20 logit (Mốc B) vs prob tuyến tính | Test-only (512 smoke) | *N/A* | `0.95162` *(Mốc B)* | Giữ làm baseline starter |
| **01** | `01_GM8_StLGB_CatRel.ipynb` | Thêm thành phần 8 `03e_StLGB_CatRel` (LGB + `pd.Categorical` + GroupRel + `cents_dist`) | 10-fold `seed=2026` | Smoke `0.909899` (chưa FULL) | — | Chỉ smoke local |
| **02** | `02_GM8_IntSpline_GLM.ipynb` | Thêm `02g_IntGLM` (Dual-Spline + pair interactions) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **03** | `03_GM8_OrdCat_CatBoost.ipynb` | Thêm `03f_StCAT_OrdTS` (CatBoost depth=4 `cat_features`) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **04** | `04_GM8_RankGauss_ResMLP.ipynb` | Thêm `05_ResMLP` (PyTorch TabularResMLP trên Rank-Gauss) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **05** | `05_GM_MultiBranch_SuperStack.ipynb` | Tổng hợp đa nhánh 01–04, 06–09 không cần train lại | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **06** | `06_GM8_GlobalAUC_XGB.ipynb` | `03g_GlobalAUC_XGB` (hàm mất mát lai BCE + Pairwise AUC) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **07** | `07_GM8_PeriodicFourier_DCNv2.ipynb` | `07_FourierDCN` (PyTorch Periodic Fourier + DCNv2) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **08** | `08_GM8_Focal_DistEB_LGB.ipynb` | `08_Focal_DistEB_LGB` (Strictly Convex Beta-Focal $\gamma=1.25$) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **09** | `09_GM8_Nystroem_KernelGLM.ipynb` | `09_RBFPoly_KernelGLM` (Multi-Bandwidth RBF + Poly-3 Nystroem) | 10-fold `seed=2026` | Chỉ smoke local | — | Chỉ smoke local |
| **10** | `10_GM80_PreprocV2_EndToEnd.ipynb` | Thay `Preproc_FE_V2` trực tiếp vào lõi 7 mô hình GM + 80/20 V5.1 | 10-fold + Refit | Không đạt kỳ vọng | `0.95156` | **Bỏ** (`< 0.95162` Mốc B; phạm bẫy offset V4.4) |
| **11** | `11_GM_PostStack_NewtonEDA_Refit.ipynb` | Post-Stack trên GM7: `85% Offset-XGB (D03+13 EDA) + 10% LGB 4 lá + 5% SplineDesign` + Full Refit (`Bậc D`); thử `Bậc E (+AmountHole)` | 10-fold `seed=2026` (`CASE_1` global OOF) | `D = 0.95128906` (`D-C = +0.962 bp`, `9/10`, `p=4.62e-6`); `E = 0.95132366` | **`D = 0.95195`**<br>`E = 0.95188` | **Giữ `D = 0.95195`**, **Bỏ `E`** |
| **12** | `12_GM_PostStack_RobustDensity_MultiSeed.ipynb` | `12B_MultiSeed3` (3 seeds trên Bậc D), thử `Depth2 + 32 RD`, `OptMeta_5Way`, pha `5% V5.1` | 10-fold `seed=2026` | `MS3 = 0.95128683`; `RD_Half = 0.951362`; `RD_Only = 0.951414`; `OptMeta = 0.951506` | `MS3 = 0.95195`<br>`RD_Half = 0.95193`<br>`RD_Only = 0.95187`<br>`OptMeta = 0.95183` | **Giữ `MS3`**, **Bỏ `RD`, `depth=2`, `OptMeta`** |
| **13** | `13_GM_PostStack_Stage2_FEv2_Peakiness_Stealth.ipynb` | Thêm `13` cột không giám sát `FEv2_Unsup` (đồng bộ Stage A/B `RelRMSE=0`) + `pd.Categorical` + giữ `depth=3`; đối chứng `+Hier6` | 10-fold `seed=2026` | `03a (HalfMix) = 0.95140341`; **`03b (Unsup100) = 0.95145913`** (`9/10` vs D, `p=3.29e-6`) | `02a = 0.95195`<br>`03a = 0.95199`<br>**`03b = 0.95200`** | **Giữ `03b = 0.95200`**; **Bỏ `Hier6`** (`p=0.993`) |
| **14** | `14_GM_PostStack_Orthogonal_CatBoost_FocalLGB.ipynb` | `OffCAT_OrdTS`, `StCAT_OrdTS`, `FocalLGB_FEv2` ở Tầng 2 | 10-fold `seed=2026` | `StCAT = 0.949125`; `FocalLGB_Stand = 0.95130413`; `OffCAT_Focal = 0.95138576` | `OffCAT_Focal = 0.95183`<br>`FocalLGB_Stand = 0.95192` | **Bỏ toàn bộ NB14** (`< 0.95195`) |
| **15** | `15_GM_PostStack_SuperMeta_PrivateSafe_Selector.ipynb` | Tự động hợp nhất NB11–14, cách ly nhánh fail, kiểm định Holm + stress-test 80% private | 10-fold `seed=2026` | `01d (NB13_03b) = 0.95145913` (`CVaR5% = +0.9203 bp`); `02d (LGB 6-seed) = 0.95145316` | *Chưa báo mới* | Giữ `NB13 03b` (`0.95200`), không tạo Slot 1 giả |

### 3.3. Chuỗi `notebooks/16` – `29` (Nhánh Layer-2 6 nhánh, AtomicV2 & LocalTargetRisk — Đỉnh Public `0.95239`)

| NB | Tên tệp / Nhánh | Ý tưởng chính | Giao thức | OOF ROC-AUC ($\Delta$ vs Control) | Public LB | Trạng thái |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **16** | `16_GM_V2_Audit_DependencyFix.ipynb` | Sửa bootstrap `INSTALL_MISSING` cho `GLM/S6E11_GM_V2_Audit.ipynb` | Technical fix | *Không có fit mới* | — | Hoàn tất sửa lỗi |
| **17** | `17_GLM_Champion_ContextQuantiles_OOF_Holdout.ipynb` | Thêm 6 cặp Conditional Context Quantiles (`CQ12`) vào OffXGB + OffCAT trên Champion Layer-2 | Outer3 `seed=2027` + Holdout 104,994 | `0.95075762` vs `0.95075305` (`+4.570 ppm`), Holdout `+6.409 ppm` | `0.95216` vs `0.95218` (ctrl) vs `0.95219` (gốc) | **Bỏ** (fail gate 30/20 ppm) |
| **18** | `18_Final95237_Artifact_Audit.ipynb` + `S6E11_Final_Results_95.237.zip` | Audit gói AtomicSupport V2 (8 cột độ nổi lưới cent) + TripleSmooth (`Smoother L2=160`) trên 6 nhánh Layer-2 | Outer3 `seed=2027` + Split 194739 F0 | Primary `+45.85 ppm`; Experimental `0.95087135` (`+118.43 ppm`) | **`0.95237`** *(Experimental)* | Giữ làm nền cho NB19–28 |
| **19** | `19_Experimental_SmootherL2_320.ipynb` | Tăng L2 penalty của smoother từ `160` lên `320` | Outer3 `seed=2027` | `0.95087703` vs Control19 `0.95087479` (`+2.24 ppm`) | `0.95236` | **Bỏ / INCONCLUSIVE** |
| **20** | `20_Experimental_Fixed_Rank20.ipynb` | Global rank blending 80/20 | Outer3 `seed=2027` | `0.95086028` (`-14.50 ppm` vs Control19) | — | **Bỏ** |
| **21** | `21_Experimental_Conditional_Rank20.ipynb` | Conditional risk rank 20 | Outer3 `seed=2027` | `0.95085809` (`-2.19 ppm` vs NB20) | — | **Bỏ** |
| **22** | `22_Recover_H20_Cache_CPU.ipynb` | Khôi phục cache H19/H20 trên CPU | Vận hành | *Không train model* | — | Tiện ích cache |
| **23** | `23_Experimental_RiskConditional_Atomic.ipynb` | Risk-conditional atomic basis | Outer3 `seed=2027` | `0.95087560` (`+0.81 ppm` vs Control19) | `0.95236` | **Bỏ** |
| **24** | `24_Experimental_LocalTargetRisk.ipynb` | 4 đặc trưng `LocalTargetRisk` (inner-5F EB $\operatorname{logit}(p_{\text{exact}})-\operatorname{logit}(p_{\text{near}})$) + 20 basis trong smoother | Outer3 `seed=2027` | **`0.95089768`** (**`+22.89 ppm`** vs Control19, `3/3` folds) | **`0.95239`** | **GIỮ — Đỉnh Public LB** |
| **25** | `25_Experimental_ContextLocalTargetRisk.ipynb` | Thêm context target-risk vào NB24 | Outer3 `seed=2027` | `0.95090614` (`+8.46 ppm` vs NB24, `2/3` folds) | `0.95239` | INCONCLUSIVE (< gate 15/10) |
| **26** | `26_Experimental_MatchedReference_Inference.ipynb` | Đổi context query basis/reference matching | Outer3 `seed=2027` | `0.95090151` (`-4.64 ppm` vs NB25, `0/3` folds) | `0.95237` | **Bỏ** |
| **27** | `27_Experimental_OffsetXGB_LocalTargetRisk.ipynb` | Đưa 4 raw `LocalTargetRisk24` vào riêng Offset-XGB (`166 -> 170`) | Outer3 `seed=2027` | `0.95090422` (`+6.54 ppm` vs NB24, `3/3` folds) | `0.95239` | INCONCLUSIVE (< gate 15/10) |
| **28** | `28_Experimental_Curvature_LocalTargetRisk.ipynb` | Phạt độ cong (curvature penalty) trên 20 basis của NB24 | Outer3 `seed=2027` | `0.95089651` (`-1.17 ppm` vs NB24, `1/3` folds) | `0.95239` | **Bỏ** (đóng nhánh LocalRisk) |
| **29** | `29_Experimental_LinearLeaf_LGB4.ipynb` | Lá tuyến tính (`linear_tree=True`, `linear_lambda=40`) cho LGB4 | Outer3 `seed=2027` | Smoke PASS (`2.717s`) | — | Chưa chạy FULL |

### 3.4. Chuỗi `notebooks/30` – `44` (Nhánh Pure ML/DL & Tối ưu Private LB — Trọng tâm `NB37`)

| NB | Tên tệp / Nhánh | Ý tưởng chính | Giao thức | OOF ROC-AUC | Public LB | Private LB | Trạng thái |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **30/31** | `30_Ultimate_Five_Ablations` & `31_H30_Partial_OOF_Audit` | 5 ablation độc lập (`H30..H34`) trên Ultimate C61 | 5-fold `seed=42` | Partial 2 folds (`279,984`): `H33 = +6.615 ppm` (`2/2`); `H32/H34` âm | — | — | Timeout 12h; chuyển H33 sang NB32 |
| **32** | `32_H33_Confirmation.ipynb` | Xác nhận `H33` (`native_cat`) trên các fold còn lại | 5-fold `seed=42` | 4 folds (`559,968`): `0.95248931` vs `0.95249116` (`-1.849 ppm`; folds 2/3 âm `-3.12 / -15.32 ppm`) | — | — | **Bỏ** (fail 2/3 confirmation gate) |
| **35** | `35_Champion_FullRefit_Only.ipynb` | Thử đổi `70% refit + 30% foldavg` -> `100% refit` trên C61 | 5-fold + Refit | Legacy metaCV `0.95116148`; outer2/3 `100/0` `-21.77 ppm` | `70/30`: `0.95159`<br>`100/0`: `0.95167` | `70/30`: `0.94861`<br>`100/0`: `0.94858` | **Bỏ** (Public tăng +8 ppm nhưng Private giảm -3 ppm) |
| **36** | `36_Champion_Balanced_Replicas.ipynb` | Tăng encoder seeds C61 từ 2 (`42/137`) lên 4 (`42/137/73/181`) | Nested 5-fold | Smoke PASS (`15.81s`) | — | — | Chưa nhận FULL |
| **🏆 37** | `37_Rebuild_MLDL_Blend_Champion68.ipynb` | Tái huấn luyện nguyên bản `M62` -> `M_rebuilt`, logit blend `75/25` & `50/50` với `C68` (`0.94868`) | M: 10-fold `s2026`; C68: 5-fold `s42` | `M_rebuilt` legacy metaCV `0.95177367`; chưa có OOF ghép C68+M | Chưa báo | **`75/25 = 0.94880`**<br>**`50/50 = 0.94882`** | **GIỮ — CHAMPION PRIVATE** |
| **38** | `38_Regularized_C68_M_Blend_Nested.ipynb` | Học trọng số phối C68/M có regularization trong nested 5-fold | Nested 5-fold | Hủy tại 12h GPU Kaggle | — | — | **Đóng** vì chi phí |
| **39** | `39_Cached_Holdout_Weight_Screen.ipynb` | Sàng lọc scalar $\alpha_M$ (BCE + L2) trên paired holdout `H` từ NB38 (`186,656` dòng, train `P=373,312`) | 5-fold trên `H` (`seed=42`) | `C68=0.949973`; `M=0.949870`; **Fixed `50/50 = 0.950116`**; Learned `0.950079` (`-36.58 ppm`, `1/5`) | — | — | **Bỏ** trọng số học; củng cố giữ `50/50` |
| **40** | `40_MLDL_Margin_Calibration_Screen.ipynb` | Platt calibrate training margin cho `F02e` của `M` | 10-fold `s2026` | `F02e`: `+2.503 ppm` (`6/10`); M sec `+0.698 ppm` | — | — | **Bỏ** (fail pooled/macro gate) |
| **41** | `41_MLDL_RealMLP_32_Screen.ipynb` | Tăng `RealMLP n_ens` từ `16` lên `32` | 10-fold `s2026` | `F04c`: `+16.045 ppm` (`5/10`, worst `-194.0 ppm`); M sec `-2.470 ppm` | — | — | **Bỏ** (fail macro/wins/worst/sec) |
| **42** | `42_MLDL_EBM_Digit_Nominal_Screen.ipynb` | Đổi 10 cột digit của `F03b EBM` từ `continuous` sang `nominal` | 10-fold `s2026` | `F03b`: `-422.707 ppm` (`1/10`, worst `-914.1 ppm`); M sec `-6.149 ppm` | — | — | **Bỏ** |
| **43** | `43_MLDL_F03a_Clean_Indicator_Screen.ipynb` | Thêm cột `is_clean` (6 flags == 0) vào `F03a` (`254 -> 255`) | 10-fold `s2026` | `F03a`: `-165.563 ppm` (`3/10`, clean AUC `-195.8 ppm`); M sec `-17.679 ppm` | — | — | **Bỏ** |
| **44** | `44_NB37_Fixed_Champion_Outer_Validation.ipynb` | Đánh giá nested 5-fold hoàn chỉnh cho NB37 50/50 cố định | Nested 5-fold | Đang dở Outer 0 sau cap 4h (`C68` xong `0.950261`, M xong 25/51 units) | — | — | Chờ resume Outer 0 |

---

## 4. Giải phẫu chi tiết kiến trúc Champion `NB37` (`50% C68 + 50% M_rebuilt`)

### 4.1. Công thức phối ngoài cùng và nhận diện tệp
Trong `notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb` (Cell 8), với $\varepsilon = 10^{-12}$, `clip(p, ε, 1 - ε)`:
$$p_{\text{blend}}(w) = \sigma\!\Big(w \cdot \operatorname{logit}(p_{\text{C68}}) + (1 - w) \cdot \operatorname{logit}(p_{M})\Big)$$
- Khi $w = 0.75$ (`submission_c68_75_m25.csv`, SHA `d1d00d85...`): Private LB = `0.94880` (`+0.00012` so với C68).
- Khi $w = 0.50$ (`submission_c68_50_m50.csv`, SHA `fe29192b...`): **Private LB = `0.94882`** (`+0.00014` so với C68, `+0.00021` so với C61).
- Phép kiểm độc lập bằng nhân tỷ số odds xác nhận sai số tối đa của cả hai file blend là `2.220446049250313e-16`.
- **Cảnh báo tên file**: `submission.csv` xuất mặc định bởi NB37 vẫn là bản sao nguyên byte của `C68` (`8dc97054...`, Private `0.94868`), không phải bản `50/50`.

### 4.2. Nhánh A — `C68` (`S6E11_Ultimate_Independent_PureMLDL.ipynb`)
- **Thiết lập huấn luyện**: `StratifiedKFold(5, shuffle=True, random_state=42)` (canonical fold SHA `6d734216...`), 2 encoder seeds `(42, 137)` (đồng thời điều khiển `arch_idx = 0/1`), chạy trên RTX 4060 Laptop GPU (`6,433.76s` = `5,062.24s` CV + `1,154.78s` refit).
- **Kỹ thuật đặc trưng (fit trong từng outer-fit)**:
  1. *Chữ ký vị trí thập phân & chế độ sạch*: `frac`, `d1`, `d2`, `is_int`, `imod10/100/1000`, `slead1/2/3`, `clean_regime = (flag_sum==0 & cvv==0 & prior_disputes==0)` và các tương tác `clean_x_*`, `hour/dow` sin-cos.
  2. *Self-supervised Ridge Behavioral Surprise* (`alpha=100`): 5 đặc trưng phần dư dự đoán `vel`, `mrs`, `log1p(amt)`, `log1p(hrs)`, `log1p(bal)` từ các biến còn lại.
  3. *15 Conditional Group Z-Scores*: theo `merchant_category`, `channel|auth_method`, `txn_band` (`prior_w = 20`).
  4. *Atomic Point-Mass & Deleted-Center Window*: tỷ lệ tập trung điểm khối (`±2`, `±10` ticks) không giám sát và tỷ lệ gian lận cửa sổ bỏ tâm `[x-5, x+5] \ {x}` nội suy 5-fold (`smooth=25`).
  5. *Exact Block-Subtraction Empirical Bayes (`SufficientStatTEEngine`)*: tính đồng thời 5-block (80% mỗi block) và 8-block (87.5%) với smoothing tỷ lệ theo kích thước mẫu `n_src / 448000`, backoff phân cấp `hier` và `Markov` theo từng dòng, pooled `cents`/`imod100`, 26 cặp 2 chiều (`13` domain + `1` cat×exact_mrs + `5` clean×cat + `7` quantile-pair).
  6. *Dual Cubic Splines*: `SplineTransformer` `10` nút `uniform` + `7` nút `quantile`.
- **8 Pillars, OOF, LOPO & Trọng số Production (`notebook_run_summary.json`)**:

| Pillar | Họ mô hình & cấu hình chính | OOF AUC | Mean Fold AUC | AP | LogLoss | Clean AUC | LOPO $\Delta$ AUC (wins) | Prod Meta Weight |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `enh_dense_glm` | FP64 GPU Newton-Cholesky GLM (`C=0.0035`, 5-block TE) | `0.950800` | `0.950831` | `0.531708` | `0.044192` | `0.897401` | *(Anchor)* | `-1.00634` |
| `glm_8block_c004` | FP64 GPU Newton-Cholesky GLM (`C=0.0040`, 8-block TE) | `0.950806` | `0.950837` | `0.531761` | `0.044187` | `0.897307` | `+0.000001` (`3/5`) | `+0.24680` |
| `enh_prunedte_res_cb` | Residual CatBoost GPU (`depth=4/5`, `iters=480/400`, offset `z_enh_cf`) | `0.950948` | `0.950983` | `0.533343` | `0.044103` | `0.897745` | `+0.000054` (`3/5`) | `+0.63412` |
| `enh_prunedte_res_lgb` | Residual LightGBM (`4/6` lá, `440/330`r, offset `z_enh_cf`) | **`0.951067`** | `0.951099` | `0.533723` | `0.044071` | `0.897957` | `+0.000029` (`3/5`) | `+0.53216` |
| `cal_zerote_res_xgb` | Residual Lossguide XGB (`6` lá, `195`r, zero-TE, offset Platt `z_cf_cal`) | `0.950889` | `0.950980` | `0.532833` | `0.044134` | `0.897439` | `-0.000014` (`3/5`) | `+0.20176` |
| `stand_lgb_ms` | Standalone LightGBM (`4/6` lá, `2200/1650`r, không offset) | `0.950637` | `0.950681` | `0.531832` | `0.044227` | `0.896259` | **`+0.000121` (`4/5`)** | `+0.28693` |
| `stand_cb_ms` | Standalone CatBoost GPU (`depth=5/6`, `1800/1450`r, không offset) | `0.949367` | `0.949419` | `0.530192` | `0.044426` | `0.894122` | `-0.000005` (`2/5`) | `+0.10417` |
| `enh_res_tabm16` | `ZeroInitResTabM16` (16-head BatchEnsemble, periodic emb, 9 ep, Last-3 SWA) | `0.950721` | `0.950816` | `0.529948` | `0.044294` | `0.897408` | `0.000000` (`2/5`) | `0.00000` |
| **C68 Nested Stack** | Platt (`C=10`) + Centered Residual Stacker (`lambda=15` chọn từ `{15,30,50}`) | **`0.951198`** | `0.951297` | `0.535174` | `0.043990` | `0.897959` | `4/5` vs best single | — |

- **Production Refit của C68**: Refit trên `100%` train (`1.25×` rounds, CatBoost standalone scale `1 + 0.6*(1.25-1) = 1.15×`), sau đó mỗi pillar trộn **`70% full-refit + 30% fold-average`** trên logit trước khi qua stacker (`Spearman hybrid vs refit = 0.999921`, `refit vs foldavg = 0.999104`).

### 4.3. Nhánh B — `M_rebuilt` (Nguồn `S6E11_Ultimate_ML_DL_Grandmaster.ipynb` trong NB37)
- **Thiết lập huấn luyện (trích `run_summary.json` & `audit_result.json`)**: `StratifiedKFold(10, shuffle=True, random_state=2026)`, 3 encoder seeds `(11, 42, 137)` cho GLM & XGB (`42 + fold` cho RealMLP & EBM), chạy trên Kaggle Tesla T4 (`CUDA 13.0`, Python `3.13.16`, `torch 2.11.0+cu130`, `pytabkit 1.8.0`, `interpret 0.7.8`, `xgboost 3.4.1`, `lightgbm 4.6.0`, `n_jobs=4`), tổng thời gian `13,784.854s` (`≈ 3h 49m 45s`), `51` main units, `81` native caches.
- **Kỹ thuật đặc trưng**:
  - `102` train-only integer keys (`24` raw, `50+` digit/precision gồm `cents`, `tenths`, `hundredths`, `rawdec`, `lead1/2`, `mod100/1000`, `14` joint/3-way keys), inner-5-fold permuted M-estimate TE (`m_default=20, m_pair=50`) + cross-field hierarchical pooled `gen_encode` (`pool m=50 -> field m=2000 -> key`), strictly inductive `log1p(KCNT)` (lọc `unique >= 8` cho GLM để tránh suy biến Hessian: $\kappa$ từ `9.8e15` về điều kiện tốt).
  - `F01e` dùng B-spline bậc 3 (`10` nút quantile, bỏ cột cơ sở đầu) + OHE + `KCNT` + interior piecewise-linear hinges ở quantile `(0.25, 0.50, 0.75)`.
  - `compute_aux_and_group_features`: inner-5-fold `LGBMRegressor` dự đoán `velocity_score` và `log1p(amount_usd)` + phần dư $(y_{\text{aux}} - \hat{y}_{\text{aux}})$ + `6` group-deviation z-scores (`mc × amount/mrs/vel`, `auth × mrs`, `channel × amount`, `device × vel`).
  - `build_realmlp_df`: biến gốc + decimal remainders + `day_of_week * velocity_score` + `floor(num)` thành categorical (`catnum`) + `KBinsDiscretizer` quantile (`7, 500, 1000` bins) + 3 domain combos + inner-5-fold `TargetEncoder`.
- **5 Mô hình (1 offset + 4 CORE4 pillars) và Meta-Stacker (`mldl_training_metrics.json` & `audit_result.json`)**:

| Thành phần | Họ mô hình & cấu hình chính | OOF AUC (float32 audit) | OOF LogLoss | LOFO Drop (wins / p-val) | Trọng số `ResDecomp` | Hệ số `rlogit` |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| `F01e_GLM_EncBag3` | Dense Spline+Hinge GLM (`C=0.05`, `newton-cholesky`) — *chỉ làm offset* | `0.951297` (`0.95129669`) | `0.043977` | *(Không vào CORE4)* | — | — |
| `F02e_OffXGB_EncBag3_CUDA` | Residual Lossguide XGB (`max_leaves=4`, `lr=0.025`, `L2=2.0`, `mean_it=348.2`, inner-3F `F01e` offset) | **`0.951340`** (`0.95133988`) | **`0.043937`** | **`-195 ppm`** (`7/10`, `p=0.00176`) | `≈ 0.481806` *(anchor: $1 - \sum w_{\text{other}}$)* | `0.500878` |
| `F03a_LiamXGB_D2_CUDA` | Standalone Depth-2 XGB (`max_depth=2`, `lr=0.03`, `L2=5.0`, `mean_it=2430.3`, 254 cột) | `0.951131` (`0.95113068`) | `0.044007` | `-126 ppm` (`7/10`, `p=0.00949`) | `0.292500` | `0.472712` |
| `F04c_RealMLP_YekenotV2_GPU` | `RealMLP_TD_Classifier` (`[512,256,128]`, SiLU, PLR, `3` epochs, `n_ens=16`, `ls_eps=0.01`) | `0.950597` (`0.95059704`) | `0.044240` | `-47 ppm` (`8/10`, `p=0.04518`) | `0.117846` | `0.223456` |
| `F03b_ZeroTE_EBM_1024` | `ExplainableBoostingClassifier` (`max_bins=1024`, `30` pairs, `4` outer bags, `max_leaves=3`, 0% TE) | `0.949451` (`0.94945053`) | `0.044562` | `-23 ppm` (`5/10`, `p=0.34706`) | `0.107848` | `0.174905` |
| `CORE4_ResDecomp_NonNeg` | $z_{F02e} + \sum w_j (z_j - z_{F02e})$, L-BFGS-B $\ell_2=10^{-4}$ | `0.951767` | `0.043794` | — | — | — |
| `CORE4_Inductive_rlogit_C0.01` | ECDF mid-rank logit (`tr_i`) + `LogisticRegression(C=0.01)` | `0.951769` | `0.043851` | — | — | — |
| **`M_rebuilt` 50/50 Meta OOF** | `0.5*logit(ResDecomp) + 0.5*logit(rlogit)` | **`0.95177367`** | `0.043800` | Brier `0.010633`; Mean fold `0.951786` | — | — |

- **3 tầng tỷ lệ 50/50 độc lập trong NB37**:
  1. Tầng meta nội bộ của `M`: `50% logit(ResDecomp_NonNeg) + 50% logit(Inductive_rlogit)`.
  2. Tầng production refit của `M`: `50% logit(CV10_meta) + 50% logit(1.11x_FullRefit_meta)` (`Spearman CV vs FullRefit = 0.999544`).
  3. Tầng ngoài cùng của `NB37`: `50% logit(C68) + 50% logit(M_rebuilt)` (`submission_c68_50_m50.csv`).
- **Tương quan & khác biệt dự đoán giữa `C68` và `M_rebuilt` trên `test.csv` (`299,984` dòng)**:
  - Spearman = `0.993594`, Pearson logit = `0.993437`, Logit RMSE = `0.339452`, Probability MAE = `0.001828`.
  - Top 2% (`6,000` ID): trùng `5,663`, khác `337` ID mỗi phía (`50/50` đổi `164` ID mỗi phía so với C68; `75/25` đổi `87` ID mỗi phía).
- **Ma trận tương quan hạng Spearman 5×5 trên `699,960` dòng OOF của `M_rebuilt`** (tính trực tiếp từ `outputs_kaggle/results_nb37.zip`):
  - `F01e-F02e = 0.99940`, `F01e-F03a = 0.98581`, `F01e-F04c = 0.98244`, `F01e-F03b = 0.97085`
  - `F02e-F03a = 0.98687`, `F02e-F04c = 0.98140`, `F02e-F03b = 0.96914`
  - `F03a-F04c = 0.97822`, `F03a-F03b = 0.96514`, `F04c-F03b = 0.97264`
- **Đường cong holdout ghép cặp `NB39` (`N = 186,656` dòng, `Spearman(C68, M) = 0.992493`)**:
  - `w_C68 = 0.00 (M)`: `0.949870`; `0.25`: `0.950040`; `0.50 (Fixed 50/50)`: `0.950116`; `0.75`: `0.950099`; `1.00 (C68)`: `0.949973` (so với BCE-learned: `0.950079`).
- **Tài liệu bổ sung trong repo**: `reports/69_NB37_Architecture_and_Results_20261211.md` (51 checks PASS ngày 11/12/2026).

---

## 5. Sơ đồ Pipeline của Champion `NB37`

```mermaid
flowchart TD
    DATA["Dữ liệu chính thức S6E11<br/>699,960 train (1.6700% fraud) / 299,984 test / 24 đặc trưng"]

    subgraph BRANCH_C68["Nhánh A: C68 (5-fold SKF seed=42, seeds 42/137, 6,434s RTX 4060)"]
        C68_FE["Kỹ thuật đặc trưng nội fold:<br/>Chữ số thập phân, Ridge Surprise, 15 Group-Z,<br/>Atomic Window, Block-Sub EB TE (5 & 8 blocks), Spline"]
        C68_P12["2 GLM FP64: enh_dense_glm, glm_8block_c004"]
        C68_P35["3 Residual Models: enh_prunedte_res_cb,<br/>enh_prunedte_res_lgb, cal_zerote_res_xgb"]
        C68_P68["3 Non-Offset / DL: stand_lgb_ms,<br/>stand_cb_ms, ZeroInitResTabM16 (SWA)"]
        C68_HYB["Mỗi pillar trộn 70% Full-Refit (1.25x) + 30% Fold-Avg"]
        C68_META["Platt (C=10) + Centered Residual Stacker (lambda=15)<br/>OOF = 0.951198 | Test -> p_C68 (Private 0.94868)"]
        C68_FE --> C68_P12 & C68_P35 & C68_P68
        C68_P12 --> C68_P35 & C68_P68
        C68_P12 & C68_P35 & C68_P68 --> C68_HYB --> C68_META
    end

    subgraph BRANCH_M["Nhánh B: M_rebuilt trong NB37 (10-fold SKF seed=2026, seeds 11/42/137, 13,785s Tesla T4)"]
        M_FE["102 keys nội fold, M-est TE + gen_encode + KCNT,<br/>Aux LGB (vel, log_amt) + 6 Group-Z, catnum/KBins"]
        M_F01["F01e Frontier Dense GLM (Spline+Hinge)<br/>OOF 0.951297 (chỉ dùng làm offset)"]
        M_F02["F02e Residual XGB (4 lá)<br/>OOF 0.951340"]
        M_F03a["F03a Standalone XGB (depth=2)<br/>OOF 0.951131"]
        M_F04c["F04c RealMLP_TD (3 ep, n_ens=16)<br/>OOF 0.950597"]
        M_F03b["F03b Zero-TE EBM (1024 bins, 30 pairs)<br/>OOF 0.949451"]
        M_META["Meta 50/50: ResDecomp_NonNeg (0.951767)<br/>+ Inductive ECDF rlogit C=0.01 (0.951769)<br/>-> Legacy metaCV OOF = 0.951774"]
        M_REFIT["Production 50% CV10 + 50% Full-Refit (1.11x)<br/>-> p_M_rebuilt"]
        M_FE --> M_F01 --> M_F02
        M_FE --> M_F03a & M_F04c & M_F03b
        M_F02 & M_F03a & M_F04c & M_F03b --> M_META --> M_REFIT
    end

    DATA --> C68_FE
    DATA --> M_FE

    C68_META --> BLEND["Logit Blend ngoài cùng (clip eps=1e-12):<br/>z_best = 0.5 * logit(p_C68) + 0.5 * logit(p_M_rebuilt)"]
    M_REFIT --> BLEND
    BLEND --> OUT["submission_c68_50_m50.csv<br/>Private LB = 0.94882 (+14 ppm vs C68; +21 ppm vs C61)<br/>(Kèm bản đối chứng 75/25: Private LB = 0.94880)"]
```

---

## 6. Các điểm mâu thuẫn, rủi ro phương pháp luận và giới hạn bằng chứng

1. **Hai nhánh kỷ lục đo trên hai tập nhãn khác nhau (Public vs Private)**:
   - `NB37 50/50` đạt kỷ lục **Private LB = `0.94882`** nhưng *chưa có* điểm Public LB được báo.
   - `NB24` đạt kỷ lục **Public LB = `0.95239`** (`Final95237` đạt `0.95237`, `NB13 03b` đạt `0.95200`) nhưng *chưa có* điểm Private LB được báo.
   - Không có bằng chứng đối chứng trên cùng tập Private giữa `NB37` và `NB24` / `Mốc A` / `Mốc B`.
2. **Mâu thuẫn tên tệp với nội dung thực tế**:
   - Tên notebook trọng tâm là `37_Rebuild_MLDL_Blend_Champion68.ipynb`, trong đó `Champion68` là `C68` (`0.94868` Private), hoàn toàn khác với `S6E11_Final_Results_95.237.zip` (`0.95237` Public).
   - File `submission.csv` mặc định do NB37 xuất ra vẫn là `C68` nguyên byte (`0.94868`), không phải `submission_c68_50_m50.csv` (`0.94882`).
   - Tại `NB11` và chuỗi Layer-2 trước đó (`NB19–24`), `submission.csv` mặc định cũng fallback về baseline cũ (`Mốc A` hoặc `Experimental 95.237`), còn file kỷ lục xuất dưới tên riêng (`recipe85_10_05_full_refit.csv`, `submission_h24_local_risk.csv`).
3. **Thiếu OOF ghép cặp hoàn chỉnh cho blend NB37**:
   - `C68` (5-fold SKF42) không xuất vector OOF cuối tương thích lineage để ghép trực tiếp với `M_rebuilt` (10-fold SKF2026). Không thể trừ trực tiếp `0.951774 - 0.951198` vì khác số fold (10 vs 5), tỷ lệ dữ liệu train mỗi fold (90% vs 80%) và quy trình meta.
   - Bằng chứng OOF ghép cặp gần nhất cho lợi ích của blend `50/50` là thí nghiệm `NB39` trên tập holdout có điều kiện `H` (`186,656` dòng, hai mô hình fit trên `373,312` dòng `P`): `50/50` đạt `0.950116`, vượt cả `C68` (`0.949973`) lẫn `M` (`0.949870`), và vượt cả trọng số học bằng BCE (`0.950079`). Thí nghiệm kiểm định đầy đủ `NB44` hiện mới hoàn thành dở Outer 0 (`37/63` units).
4. **Giới hạn nesting & rò rỉ gián tiếp nhẹ trong các nhánh thành phần**:
   - Cả `C68` và `M_rebuilt` đều fit meta-stacker bằng cách tái sử dụng `global base OOF` (một hàng meta-training có base prediction đến từ mô hình đã thấy nhãn của meta-validation fold).
   - Trong `M_rebuilt`, TE và offset GLM được tạo trên toàn `outer-fit` trước khi tách 10% inner early stopping (khiến `best_iteration` không hoàn toàn độc lập với TE).
   - Trong `C68`, `SufficientStatTEEngine` inner-5-block được tái sử dụng khi cross-fit GLM offset và calibration margin trên `y_fit` trong khi query dùng raw margin. (Không có nhãn `outer-held` nào lọt trực tiếp vào base fitting).
5. **Đóng góp thực tế của thành phần Deep Learning**:
   - Trong `C68`, `enh_res_tabm16` có OOF đơn lẻ `0.950721` (LOPO `0.000000`) và trọng số production in làm tròn `0.00000`, nên không thể quy công cải thiện Private của C68 cho TabM.
   - Trong `M_rebuilt`, `F04c_RealMLP` (OOF `0.950597`) đóng góp LOFO `+47 ppm` (`8/10` folds, `p = 0.045`) trong metaCV nội bộ và trọng số khoảng `0.117846` trong `ResDecomp`; tuy nhiên khi ghép `C68 + M_rebuilt`, không thể tách riêng phần tăng `+140 ppm` Private là do RealMLP, EBM hay sự khác biệt feature/fold giữa hai pipeline.
   - Ở `NB41`, tăng `RealMLP n_ens` từ `16` lên `32` tăng OOF đơn lẻ `+16.05 ppm` nhưng làm giảm nhẹ secondary M (`-2.47 ppm`) và không ổn định (`5/10` folds).
6. **Phân kỳ giữa CV / Public LB và Private LB**:
   - `NB35`: chuyển từ `70/30` sang `100/0` full refit làm Public LB tăng `+0.00008` (`0.95159 -> 0.95167`) nhưng Private LB giảm `-0.00003` (`0.94861 -> 0.94858`).
   - `NB12` & `NB14`: tăng OOF trên `V7.2` (`OptMeta +21.7 bp`, `RD_Only +12.5 bp`, `OffCAT+Focal +9.7 bp`, `FocalLGB_Stand +1.5 bp`) đều dẫn tới **giảm** Public LB (`0.95183–0.95193 < 0.95195`), do `CASE_1` dùng lại `gm_inner3_oof.npz` toàn cục.

---

## 7. Danh sách số liệu còn thiếu (`% TODO`) & trạng thái công cụ biên dịch

### 7.1. Số liệu chưa có trong repo
1. **Thông tin tác giả & hội nghị**: Tên các tác giả, đơn vị công tác, email (sẽ đặt `% TODO` rõ ràng).
2. **Ngôn ngữ & giới hạn trang**: Mặc định tiếng Việt có dấu (hoặc tiếng Anh theo xác nhận người dùng); giới hạn số trang tối đa của bài tập lớn / FJCAI 2027.
3. **Các điểm Leaderboard chưa báo trong repo**:
   - Public LB của `NB37` (`50/50`, `75/25`, `M_rebuilt`).
   - Private LB của `M_rebuilt` riêng, `Mốc A`, `Mốc B`, `V5.1`, `NB11–15`, `GLM Champion Layer-2`, `Final95237`, `NB24`.
   - Thứ hạng cụ thể trên bảng xếp hạng Kaggle (nếu muốn đưa vào bài báo).
4. **Kết quả chưa hoàn tất**:
   - `NB44` hoàn chỉnh 5 outer folds cho `NB37 50/50` (hiện mới có 37/63 units của Outer 0; `C68` outer0 held AUC = `0.950261`).
   - `NB01–NB09`, `NB29`, `NB36` mới chỉ có kiểm thử `SMOKE` local, chưa chạy `FULL`.

### 7.2. Trạng thái môi trường local & tài nguyên cho các bước sau
- **Biên dịch LaTeX**: Máy local **không** cài đặt `pdflatex`, `xelatex`, `lualatex` hay `tectonic` (đã kiểm tra qua `PATH`, `C:\texlive`, `MiKTeX`). Do đó ở Bước 6 sẽ đóng gói đầy đủ thành `reports/fjcai_paper/paper_overleaf.zip` để tải lên Overleaf biên dịch.
- **Python & thư viện**: Python hệ thống `3.14` hiện chỉ có `pip`; các gói `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost` nằm rải rác trong `outputs/*/local_deps` hoặc `.venv` (nếu cần vẽ hình Bước 3 sẽ kiểm tra `.venv` / cài tạm hoặc dùng matplotlib có sẵn).
- **Dữ liệu sẵn có để vẽ hình ở Bước 3**:
  - `outputs_kaggle/results_nb37.zip`: chứa `F01e_oof.npy`, `F02e_oof.npy`, `F03a_oof.npy`, `F03b_oof.npy`, `F04c_oof.npy`, `final_oof.npy`, `mldl_oof_with_ids.csv` (`699,960` dòng), `mldl_training_metrics.json`, `diagnostic_summary.png`.
  - `outputs/37_mldl_blend/received_20261208/`: chứa 5 file CSV test (`299,984` dòng mỗi file) để tính trực tiếp biểu đồ phân bố/tương quan `C68` vs `M_rebuilt` vs `50/50`.
  - `outputs/champion94868_drive_audit_20261207/received/artifacts/notebook_run_summary.json`: chứa bảng đầy đủ 8 pillars của `C68`.
  - `outputs_kaggle/holdout_metrics.zip`: chứa bảng đối chứng `NB39` trên 5 fold của holdout `H`.
