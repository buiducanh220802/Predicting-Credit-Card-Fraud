# Danh sách Kiểm tra & Truy vết Nguồn (`99_checklist.md`)

## 1. Tự kiểm tra hoàn thành (Bước 6)

- [x] **Mọi con số đối chiếu được với file nguồn**: Toàn bộ số liệu về kích thước dữ liệu, OOF ROC-AUC, LogLoss, Brier, LOFO/LOPO, tương quan Spearman, kết quả cắt bỏ (`NB12–15`, `NB32`, `NB35`, `NB39–43`), trọng số meta và điểm Leaderboard đều trích trực tiếp từ tệp gốc, kết quả kiểm toán hoặc từ xác nhận của người dùng (có bảng truy vết chi tiết ở Mục 2).
- [ ] **Nội dung mẫu & placeholder trước khi nộp**: Đã xóa toàn bộ các mục hướng dẫn mẫu của template gốc (*Ease of Use*, *Prepare your paper*, `ex.jpg`, ví dụ bảng/hình mẫu, `IEEEhowto:kopka`, `Nguyễn Văn A` -- xác nhận 0 kết quả sót bằng script); đã điền đơn vị thật (`Trường Đại học Công nghệ, ĐHQGHN -- Nhóm INT3405E_4_Group05`) và lời cảm tạ học phần (`2627I_INT3405E_4`). **Hiện chỉ còn `% TODO` cho họ tên tác giả và email cá nhân** trong `main.tex`. Chỉ đánh dấu hoàn tất toàn phần sau khi tác giả điền tên và email thật.
- [x] **Số trang & bố cục**: Người dùng xác nhận giới hạn trang thoải mái; biên dịch Overleaf trước đó (`pdfLaTeX`) ra `10` trang, `0` cảnh báo `Overfull \hbox`, `0` lỗi tham chiếu/trích dẫn. Sau lượt hợp nhất phản biện Báo cáo 70 và bản PDF 8 trang (sửa Bảng I theo `data/train.csv`, thêm `VALIDATION_AUDIT.md` & mốc Kaggle API, cập nhật Hình 6 và 22 `\bibitem`), cần tải bản `paper_overleaf.zip` mới lên Overleaf để xác nhận lại số trang và hình ảnh.
- [x] **Mọi `\ref` và `\cite` đều phân giải được**: Đã kiểm tra tự động trên `main.tex` và toàn bộ `figures/fig_*.tex`:
  - `Missing refs = 0`, `Unused labels = 0` (`16/16` nhãn khớp).
  - `Missing cites = 0`, `Unused bibitems = 0` (`22/22` nguồn tham khảo khớp).
  - Số từ Tóm tắt = `196` từ (nằm trong ngưỡng `150--200` từ), `0` ký tự toán học/đặc biệt trong Tiêu đề và Tóm tắt.
  - Cân bằng ngoặc nhọn `{}` (`diff = 0`) và môi trường `\begin`/`\end` đạt 100% ở tất cả 7 file `.tex`; tất cả `65` hàng bảng khớp đúng số cột.
- [ ] **Biên dịch PDF cục bộ (`pdflatex`)**: Máy cục bộ **không cài** `pdflatex` / `xelatex` / `lualatex` / MiKTeX / TeX Live, nên **chưa xuất được `main.pdf` tại local**. Đã đóng gói trọn bộ mã nguồn LaTeX, lớp `IEEEtran.cls` và thư mục `figures/` vào `reports/fjcai_paper/paper_overleaf.zip` để tải trực tiếp lên Overleaf biên dịch 2 lần bằng **`pdfLaTeX`** (**Menu → Compiler → `pdfLaTeX`**, tránh dùng `LaTeX`/`-pdfdvi`).

### Lưu ý tương thích template và các lỗi Overleaf đã vá
Toàn bộ lề trang (`geometry`), kích thước chữ (`9pt`), header FJCAI 2027, `\maketitle`, `abstract`, `IEEEkeywords`, `\balance` của `FJCAI2027_Template_LaTeX.tex` được giữ nguyên vẹn, kèm các điều chỉnh tương thích tối thiểu:
1. Tắt `%\usepackage{subcaption}` vì xung đột với `\usepackage[font=footnotesize]{subfig}` sẵn có trong chính template khi biên dịch trên Overleaf / TeX Live.
2. Tắt `%\usepackage[english]{babel}` đúng theo ghi chú gốc của template (`% có thể bỏ đi nếu bài viết tiếng Việt`) để tiêu đề tự động hiển thị *Hình* và *Bảng* bằng tiếng Việt.
3. Tắt hai dòng nạp trùng `%\usepackage[pdftex]{graphicx}` và `%\usepackage[dvips]{graphicx}` trong khối `\ifCLASSINFOpdf ... \fi` (chỉ giữ một lệnh `\usepackage{graphicx}` ở dòng 16) để xử lý triệt để lỗi nghiêm trọng `Option clash for package graphicx` trên TeX Live 2026 của Overleaf.
4. Sửa toàn bộ lỗi biên dịch Overleaf và rà soát khoa học theo [70_ML_Reports_Critical_Review_20261211.md](../70_ML_Reports_Critical_Review_20261211.md): chuẩn hóa mọi đơn vị `1 ppm = 10^{-6}` và `1 bp = 100 ppm`; thu hẹp phát biểu "trực giao / độc lập / i.i.d."; sửa chiều trích dẫn Grinsztajn et al. (2022) và thuật ngữ `odds`; bổ sung paired DeLong CI trên Holdout $H$, minh họa Holm 4 kiểm định LOFO (`RealMLP p_Holm = 0.09036`), chỉ số AP & Recall@2%; tách phạm vi OOF của $M_{\mathrm{rebuilt}}$ khỏi hai dòng blend ở Bảng II; chuyển Bảng IV sang `table*` toàn chiều ngang; sửa sơ đồ Hình 1 (`F01e` chỉ nối vào `F02e`, `text width` chống chồng hộp) và quy đổi Hình 6 sang $\Delta\text{ROC-AUC}$ (ppm) có mốc 0 tại C68.

---

## 2. Bảng truy vết nguồn (Source Traceability)

| Nhóm số liệu trong bài báo | Giá trị chính | Tệp nguồn / Báo cáo đối chiếu trong repo |
| :--- | :--- | :--- |
| Kích thước, nhãn & phân nhóm `train.csv` | `699,960` train, `11,689` fraud (`1.6700%`), `299,984` test; `device_type=8`, 6 cờ `4.73%–16.50%`, `mrs<13.1` (`12,736` = `0%`), `cvv=2` (`41.73%`), `clean` (`433,210` / `1,562`) | Đo kiểm trực tiếp trên `data/train.csv` (sửa sai số kế thừa từ `eda_master_report_gm80.md`) |
| Kiểm định hoán vị, QuantileDMatrix & Public/Priv sim | Null perm `0.505662 ± 0.003330` (`max |z|=1.57`), XGB `base_score=0.5` (`-439 ppm`), 400 cặp `60k/240k` (`std=0.003712`, `40.75% >= 0.003`) | `outputs/champion94868_drive_audit_20261207/received/reports/VALIDATION_AUDIT.md` |
| Nhật ký Kaggle API nhóm `INT3405E_4_Group05` | 41 bài nộp, hạng `#929/3,768`; Private nền (`V3 0.94830`, `V5.1 0.94843`, `A 0.94780`, `B 0.94807`, `L2 0.94828`); `08/12`: `NB37 50/50 Pub 0.95178`, `M Pub 0.95158 / Priv 0.94862` | Nhật ký Kaggle API tài khoản `INT3405E_4_Group05` (đối chiếu trong bản PDF 8 trang của nhóm) |
| Phân tích EDA, i.i.d. & điểm khối | Adversarial AUC `0.50160`, `id` $p=0.4054$, `velocity=0` (`6.93%`), `pos_atm_x_bill` (`18.07%`) | `reports/eda_master_report_gm80.md` |
| Mốc A, Mốc B, V3, V5.1, V7.2/V7.3 | A (`0.95154` Pub, OOF `0.951267`), B (`0.95162` Pub), V5.1 (`0.95123` Pub), V7.2 (`0.951279`) | `AGENTS.md`, `reports/experiment_history.md`, `version/Submit_V7/outputs/V7.2.zip` |
| Chuỗi `NB10–NB15` | `NB10` (`0.95156`), `NB11-D` (`0.95195`), `NB12` (`0.95195` / RD `0.95187`), `NB13-03b` (`0.95200`), `NB14` (`0.95183` / `0.95192`) | `reports/experiment_history.md`, `reports/experiment_log.md` (R10–R22) |
| Nhánh Layer-2 `NB17–NB24` | GLM L2 (`0.95219`), Final95237 (`0.95237`), `NB24` (`0.950898` OOF, `0.95239` Public) | `reports/18_Final95237_ZIP_Audit_20261130.md`, `reports/HANDOFF_S6E11_AFTER_NB26_20261130.md` |
| `NB24` Private LB | `0.94828` | Người dùng xác nhận trực tiếp (11/12/2026) |
| Nhánh `C61`, `NB32`, `NB35` | `C61` (`0.951172`, `0.95158` Pub, `0.94861` Priv); `NB35 100/0` (`0.95167` Pub, `0.94858` Priv) | `reports/34_H33_Confirmation_Decision_20261207.txt`, `reports/36_NB35_FULL_Decision_20261207.txt` |
| Nhánh `C68` (8 trụ cột) | OOF `0.951198`, Public `0.95163`, Private `0.94868`, `clean_regime` (`13.36%` pos / `47.16%` AUC loss), 8 pillar AUCs & LOPO | `outputs/champion94868_drive_audit_20261207/received/artifacts/notebook_run_summary.json`, `reports/38_Champion94868_MLDL62_Blend_Assessment_20261207.txt` |
| Nhánh `M_rebuilt` (`NB37`) | Tesla T4 `13,784.854s`, `51` units / `81` caches, legacy metaCV OOF `0.95177367`, `F01e/F02e/F03a/F04c/F03b` AUCs, LOFO, Spearman 5×5, `fold_aucs` | `outputs_kaggle/results_nb37.zip`, `outputs/37_mldl_blend/received_20261208/audit_result.json`, `reports/40_NB37_FULL_Results_20261208.txt`, `reports/69_NB37_Architecture_and_Results_20261211.md` |
| Độ đa dạng & Private `NB37` (08/12) | Spearman `0.993594`, Top-2% đổi `337` ID (`164` cho `50/50`); `75/25` Priv `0.94880`; `50/50` Priv `0.94882` | `outputs/37_mldl_blend/received_20261208/audit_result.json`, `best_measured_reference.json`, `reports/64_Best_Version_Reanalysis_20261210.txt` |
| Cập nhật `NB37` mới nhất (11/12) | Private `0.94893`, Public `0.95240` | Người dùng cung cấp bổ sung (11/12/2026); chưa gắn CSV/SHA mới |
| Holdout $H$ paired CI & AP/Recall | `50/50 - C68 = +142.2 ppm [-89.7; +374.1]`, `50/50 - M = +246.0 [+25.0; +467.0]`, `50/50 - 75/25 = +17.1 [-97.5; +131.7]`; AP gộp ngưỡng (`M 1,731` vs `50/50 1,728` ca trong top `3,733`) | `outputs/44_fixed_champion_validation/historical_holdout/summary.json`, `outputs/70_ml_reports_review_20261211/rebuttal_metrics_verification.json` (`31/31`), `reports/fjcai_paper/figures/make_figures.py` |
| Chuẩn hóa đơn vị & Holm 4 LOFO | `unit_corrections.csv`; `RealMLP p_gốc = 0.04518 -> p_Holm = 0.09036` | `outputs/70_ml_reports_review_20261211/unit_corrections.csv`, `outputs/70_ml_reports_review_20261211/verification.json` |
| Chuỗi `NB39–NB44` | `NB39` (`-36.58 ppm`); `NB40–43`; `NB44` outer 0 (`C68 12/12`, `M 25/51` main units, tổng `37/63`, `paired=0`) | `outputs_kaggle/holdout_metrics.zip`, `outputs/40_41..43/.../audit_result.json`, `reports/68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt` |

---

## 3. Danh sách các `% TODO` còn lại để người dùng xử lý

1. **Họ tên tác giả & email (`main.tex`, khối `\author{...}`)**: Điền họ tên tác giả và địa chỉ email thật thay cho `[Tên Tác giả 1]`, `[email\_tac\_gia\_1] -- TODO` (đơn vị `Trường Đại học Công nghệ, ĐHQGHN (Nhóm INT3405E_4_Group05)` và lời cảm tạ đã điền).
2. **Xác nhận tệp CSV/SHA cho mốc cập nhật `0.94893 / 0.95240`**: Nếu điểm `0.94893` Private / `0.95240` Public là điểm mới trên đúng tệp `submission_c68_50_m50.csv` (SHA `fe29192b...`) hoặc từ một lần xuất/tinh chỉnh khác của NB37, hãy cập nhật chú thích Bảng II, Bảng V và Hình 6 tương ứng.
3. **Biên dịch trên Overleaf & kiểm tra trực quan**:
   - Tải tệp `reports/fjcai_paper/paper_overleaf.zip` lên Overleaf (`New Project -> Upload Project`).
   - Vào **Menu → Compiler** và chọn **`pdfLaTeX`** (quan trọng: không để trình biên dịch `LaTeX` / `-pdfdvi` vì sẽ mất hỗ trợ phông/màu TikZ tốt nhất của `pdfLaTeX`), sau đó biên dịch 2 lần.
   - Kiểm tra trực quan xem có cảnh báo `Overfull \hbox` hoặc nhãn trục đè nhau trong các hình `pgfplots` không, rồi tải `main.pdf` về lưu vào `reports/fjcai_paper/main.pdf`.
4. **Tài liệu tham khảo**: Toàn bộ 22 `\bibitem` là các công trình học thuật chuẩn mực (kể cả cuộc thi Kaggle S6E11, Dal Pozzolo et al. 2018, Fawcett 2006, Cawley & Talbot 2010). Có thể rà soát lại thứ tự/định dạng theo yêu cầu giảng viên nếu cần.
