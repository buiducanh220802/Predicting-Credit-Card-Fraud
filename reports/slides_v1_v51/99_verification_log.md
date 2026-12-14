# Nhật ký Kiểm chứng Chéo — Bộ slide V1 → V3 → V5.1

## 1. Kiểm tra tĩnh mã nguồn LaTeX & tài sản

- **Số slide chính:** `20` (20 slide từ trang bìa tới Cảm ơn).
- **Số slide phụ lục:** `3` (A1--A3).
- **Tổng frame:** `23`.
- **Số lỗi tĩnh phát hiện:** `0` (cân bằng ngoặc, đóng mở môi trường, escape `&`/`_`/`%`, số cột `tabular`, `[fragile]` cho `lstlisting`, ASCII trong `lstlisting`/`\texttt`, tồn tại file `\input`/`\includegraphics`, có đủ `\speak` kèm `Nguồn:`).
- **Trạng thái biên dịch PDF local:** Máy Windows hiện tại không có `xelatex`/`lualatex`/`pdflatex`/`tectonic` trong `PATH` nên chưa biên dịch `main.pdf` tại chỗ; gói đã kiểm tĩnh và đóng gói chuẩn `XeLaTeX` cho Overleaf.

## 2. Đối chiếu toàn diện với nguồn gốc (40 khẳng định)

Kết quả: **`40/40 KHỚP`**.

| STT | Khẳng định trên slide | Nguồn gốc đối chiếu | Giá trị nguồn | Kết quả |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Slide 3: Train có 699.960 dòng | `data/train.csv` | `699,960` | **KHỚP** |
| 2 | Slide 3: Train có 11.689 ca dương tính (1,6700%) | `data/train.csv` | `11,689 (1.6700%)` | **KHỚP** |
| 3 | Slide 3: Test và sample có 299.984 dòng | `data/test.csv, sample_submission.csv` | `299,984 / 299,984` | **KHỚP** |
| 4 | Slide 4: Có 24 đặc trưng gốc | `data/test.csv (25 cột trừ id)` | `24 features` | **KHỚP** |
| 5 | Slide 5 EDA: cvv_retry_count = 2 đạt 41,73% | `data/train.csv (eda_signals)` | `41.73%` | **KHỚP** |
| 6 | Slide 5 EDA: ip_country_mismatch = True đạt 16,50% | `data/train.csv (eda_signals)` | `16.5%` | **KHỚP** |
| 7 | Slide 5 EDA: is_ai_generated_scam = True đạt 15,22% | `data/train.csv (eda_signals)` | `15.22%` | **KHỚP** |
| 8 | Slide 5 EDA: auth = Biometric đạt 0,50% | `data/train.csv (eda_signals)` | `0.5%` | **KHỚP** |
| 9 | Slide 8: V2 release trùng byte V3 (SHA 2cfae2ca...) | `lineage_audit.json` | `same_submission_bytes=True` | **KHỚP** |
| 10 | Slide 9: V1 rank blend 45/35/20 (GLM/XGB/LGB) | `V1_Frozen_original.ipynb cell 20` | `w_glm=0.45, w_xgb=0.35, w_lgb=0.20` | **KHỚP** |
| 11 | Slide 9: V1 GLM OOF = 0,9504425 | `V1_README_original.md §2` | `0.9504425` | **KHỚP** |
| 12 | Slide 9: V1 LGB OOF = 0,9504212 | `V1_README_original.md §2` | `0.9504212` | **KHỚP** |
| 13 | Slide 9: V1 XGB 3-seed OOF = 0,9504396 | `V1_README_original.md §2` | `0.9504396` | **KHỚP** |
| 14 | Slide 9: V1 Ensemble OOF = 0,9508989 | `V3_final_ensemble_summary_original.json` | `0.9508988577` | **KHỚP** |
| 15 | Slide 6/10: MRS q90 = 51,6; đuôi rơi 15,52% -> 4,14% -> 7,20% | `data/train.csv (MRS bins)` | `q90=51.6, tail=[15.5247, 4.1445, 7.2041]` | **KHỚP** |
| 16 | Slide 6: Public LB V1 = 0,95069 | `V1_README_original.md §2` | `0.95069` | **KHỚP** |
| 17 | Slide 6: V1 TargetEncoder smooth=50, cv=5 | `V1_Frozen_original.ipynb cell 12` | `TargetEncoder(smooth=50.0, cv=5)` | **KHỚP** |
| 18 | Slide 7: V3 có 10 thành viên thuộc 4 họ | `v3_manifest_original.json` | `10 members` | **KHỚP** |
| 19 | Slide 7: V3 dùng 10-knot Uniform & 7-knot Quantile spline | `V3_Research_archived_as_V2_original.ipynb cell 9` | `n_knots=10 uniform, n_knots=7 quantile` | **KHỚP** |
| 20 | Slide 11: V3 mean prob = 0,016599 | `V3_README_archived_as_V2_original.md §2` | `0.016599` | **KHỚP** |
| 21 | Slide 8: C2 XGB Offset mạnh nhất V3 = 0,9508547 | `v3_manifest_original.json` | `0.9508547` | **KHỚP** |
| 22 | Slide 8: D1 CatBoost đơn = 0,9498938, weight 13,27% | `v3_manifest_original.json` | `auc=0.9498938, w=13.27%` | **KHỚP** |
| 23 | Slide 8: V4.4 đổi offset A3->A4 làm C2 tụt 0,950876->0,950846 | `V4.4.zip::component_summary.json & V4.4_screen.json` | `C2: 0.950876->0.950846, 1/5 fold` | **KHỚP** |
| 24 | Slide 9: V3 OOF = 0,9510771 (+1,78 bp, 5/5 fold, p=0,0080) | `V3_final_ensemble_summary_original.json` | `oof=0.9510771, p=0.008` | **KHỚP** |
| 25 | Slide 9: V3 secondary split seed=7 đạt 0,9510790 | `V3_final_ensemble_summary_original.json` | `0.9510790` | **KHỚP** |
| 26 | Slide 9: Public LB V3 = 0,95092 (+2,3 bp vs V1) | `V3_README_archived_as_V2_original.md §2` | `0.95092` | **KHỚP** |
| 27 | Slide 10: V5.1 pilot multiplier 1,10 & C2 74-1284, D2 31-1553 | `V5_01_Full_Refit.ipynb cell 12 & rounds_5fold.csv` | `C2=[74..1284], D2=[31..1553]` | **KHỚP** |
| 28 | Slide 11: V5.1 full mean prob = 0,016663 | `audit.json / v51_refit_test.csv` | `0.01666263` | **KHỚP** |
| 29 | Slide 16: V5.1 giữ bank[m][0] (OOF V3) trong changed | `V5_01_Full_Refit.ipynb cell 12` | `changed={m:(bank[m][0], ...)}` | **KHỚP** |
| 30 | Slide 16: V3 Platt kiểm hệ số dương (gamma>0) | `V3 cell 19 & V5.1 cell 5` | `assert PLATT_COEF > 0.0` | **KHỚP** |
| 31 | Slide 17: Public LB V5.1 = 0,95123 (+3,1 bp vs V3) | `V6 cell 0 & experiment_history.md` | `0.95123 (+0.00031 vs 0.95092)` | **KHỚP** |
| 32 | Slide 17: Spearman V3 vs V5.1 test = 0,999396, MAE = 0,000576 | `V5.1.zip::refit.json & audit.json` | `spearman=0.999396` | **KHỚP** |
| 33 | Slide 17: Mốc B = 0,95162, Spearman GM-V5.1 = 0,992828 | `AGENTS.md & audit.json` | `0.95162, r_s=0.992828` | **KHỚP** |
| 34 | Slide 18: V5.2 đạt delta=0, 0/5 fold qua maxT | `V5.2.zip::pair_screen.json` | `delta=0.0, folds_up=0` | **KHỚP** |
| 35 | Slide 18: V6 EBM+Digit tăng +0,262 bp nhưng chỉ thắng 3/5 fold | `v6.zip::screening.csv` | `delta=0.262 bp, wins=3` | **KHỚP** |
| 36 | Slide A1: Full rounds B2=2800, B3=2200, B6=376, C0=2543, C2=844, D1=3611, D2=1178 | `V5.1.zip::rounds_full.json` | `{'C0': 2543, 'B6': 376, 'C2': 844, 'D1': 3611, 'D2': 1178}` | **KHỚP** |
| 37 | Slide A1: 5 seeds chính (7,42,101,777,2026) & 3 seeds B5/D1 (7,42,2026) | `V5.1.zip::refit.json` | `[7, 42, 101, 777, 2026]` | **KHỚP** |
| 38 | Slide 18: V4.1 bỏ lead2 giảm còn 0,95106075 (-0,163 bp) | `V4.1.zip::V4.1_screen.json` | `0.95106075` | **KHỚP** |
| 39 | Slide A2: V6 residual_std screening.csv ghi p=0,4304 (lịch sử 0,506) | `v6.zip::screening.csv & experiment_history.md` | `p_delong=0.430432` | **KHỚP** |
| 40 | Slide A3: V3 Platt coef=2,2387 | `V3_final_ensemble_summary_original.json` | `platt_coef=2.238701` | **KHỚP** |

## 3. Đóng gói Overleaf ZIP

- **Tệp ZIP:** `D:\Antigravity_S6E11\reports\slides_v1_v51_overleaf.zip`
- **Số tệp bên trong:** `29`
- **Kích thước:** `719,002` bytes
- **Kiểm tra CRC (`testzip()`):** `PASS`
