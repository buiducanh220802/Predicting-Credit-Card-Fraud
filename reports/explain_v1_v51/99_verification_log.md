# Nhật ký kiểm chứng chéo và bàn giao

Mục lục: [Phạm vi](#scope) · [Mẫu ngẫu nhiên](#random) · [Kiểm kỹ thuật](#technical) · [Giới hạn](#limits).

Đọc [tổng quan](01_overview.md), [presentation kit](06_presentation_kit.md) và [khoảng trống](08_inconsistencies_and_gaps.md).

<a id="scope"></a>
## Phạm vi kiểm chứng

**[Sự thật từ repo]** Script [_evidence/full/verify_full_package.py](_evidence/full/verify_full_package.py) đọc lại nguồn gốc, CSV đầy đủ, JSON/ZIP và array OOF; không fit mô hình, không học lại meta, không truy cập Kaggle. Chạy trong process Python mới.

Đối chiếu **35** khẳng định lấy mẫu ngẫu nhiên không hoàn lại từ pool **51**, bằng `random.Random(20261213).sample`. Seed này chỉ chọn câu để audit, không phải seed huấn luyện. Tất cả pool vẫn được kiểm để không bỏ qua lỗi ngoài mẫu. Nguồn: [verification_full.json](_evidence/full/verification_full.json), random_sample/checks.

Quy ước nguồn: tên notebook V1/V3 và JSON gốc rút gọn trong bảng thuộc `outputs/v3_to_v51_lineage_20261213/sources/`; V5.1 thuộc `references/`; `ZIP::member` là member đã đọc trực tiếp, không phải file được đoán từ tên. Cell đánh từ 0, gồm Markdown.

<a id="random"></a>
## Bảng đối chiếu ngẫu nhiên

| Mã pool | Khẳng định đã đối chiếu | Nguồn đã mở | Kết quả |
|---|---|---|---|
| 1 | Train có 699.960 dòng và 26 cột | `data/train.csv, full CSV reread` | KHỚP |
| 2 | Test có 299.984 dòng và 25 cột | `data/test.csv, full CSV reread` | KHỚP |
| 3 | Sample có 299.984 dòng, hai cột id,is_fraud | `data/sample_submission.csv, full CSV reread` | KHỚP |
| 4 | Train có 11.689 nhãn dương và 688.271 nhãn âm | `data/train.csv, is_fraud sum` | KHỚP |
| 5 | Train/test không có ô thiếu dữ liệu | `data/train.csv + data/test.csv, full CSV isna sum` | KHỚP |
| 7 | Số mức merchant/card/auth/channel/device là 12/5/5/5/8 | `data/train.csv, nunique of merchant/card/auth/channel/device` | KHỚP |
| 8 | ID test và sample trùng nhau theo đúng thứ tự | `data/test.csv and sample_submission.csv, full array equality` | KHỚP |
| 9 | SHA notebook V1 gốc đúng bản đã đối chiếu | `outputs\v3_to_v51_lineage_20261213\sources\V1_Frozen_original.ipynb` | KHỚP |
| 11 | gm_test.csv đúng SHA của mốc A được pin trong AGENTS | `kaggle_inputs/gm_test.csv; AGENTS.md` | KHỚP |
| 12 | v51_refit_test.csv đúng SHA của thành phần V5.1 được pin | `kaggle_inputs/v51_refit_test.csv; AGENTS.md` | KHỚP |
| 14 | V1 XGB dùng seed 7/42/2026 | `V1_Frozen_original.ipynb, cell2` | KHỚP |
| 17 | Constructor TargetEncoder V1 không truyền random_state | `V1_Frozen_original.ipynb, cell12, AST constructor inspection` | KHỚP |
| 18 | Bank chính V3 dùng năm seed 7/42/101/777/2026 | `V3_Research_archived_as_V2_original.ipynb, cell2` | KHỚP |
| 19 | Inner margin V3 dùng 5 fold và seed 42/2026 | `V3_Research_archived_as_V2_original.ipynb, cell2` | KHỚP |
| 20 | Manifest cuối V3 giữ 10 thành viên | `v3_manifest_original.json, members` | KHỚP |
| 21 | Pooled OOF V3 lưu là 0,9510770826396684 | `V3_final_ensemble_summary_original.json, final_oof_auc` | KHỚP |
| 23 | Cả năm AUC fold V3 đã lưu đều cao hơn fold V1 tương ứng | `V3_final_ensemble_summary_original.json, win_folds/v1_folds` | KHỚP |
| 24 | Secondary meta seed7 lưu OOF 0,9510789930956591 | `V3_final_ensemble_summary_original.json, seed7_nested_auc` | KHỚP |
| 25 | Bootstrap lưu p-value 0,008 | `V3_final_ensemble_summary_original.json, bootstrap_1000.p_value` | KHỚP |
| 30 | Platt dùng C=10, max_iter=1000 và assert slope dương | `V3 original, cell19` | KHỚP |
| 31 | Platt có assert AUC OOF không đổi | `V3 original, cell19` | KHỚP |
| 32 | Metadata FULL A3 ghi 209 cột | `C:/Users/ADMIN/Downloads/research_v3.zip::research_v3/checkpoints/A3_GLM_Bag5_meta.json, meta.n_cols` | KHỚP |
| 34 | Tính lại Spearman từ OOF gốc khớp ma trận đã lưu với sai số dưới 1e-10 | `research_v3.zip::*_oof.npy; Summary.spearman_corr_matrix, full arrays` | KHỚP |
| 35 | Public V1 được README ghi là 0,95069 | `sources/V1_README_original.md, results section` | KHỚP |
| 36 | Public V3 được README ghi là 0,95092 | `sources/V3_README_archived_as_V2_original.md, results section` | KHỚP |
| 38 | Full refit C0 dùng 2.543 rounds | `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/refit.json, rounds.C0` | KHỚP |
| 40 | Full refit C2 dùng 844 rounds | `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/refit.json, rounds.C2` | KHỚP |
| 42 | Full refit D2 dùng 1.178 rounds | `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/refit.json, rounds.D2` | KHỚP |
| 43 | V5.1 refit ghi đủ train rows và năm seed đúng recipe | `V5.1.zip::s6e11_v5/full/refit/refit.json` | KHỚP |
| 44 | V5.1 ghi test Spearman với V3 là 0,9993963263006167 | `V5.1.zip::s6e11_v5/full/refit/refit.json, test_spearman` | KHỚP |
| 45 | Policy rounds full refit nhân median pilot với 1,10 | `references/V5_01_Full_Refit.ipynb, cell12` | KHỚP |
| 46 | Ensemble V4.1 có AUC làm tròn 0,95106075 | `version/Submit_V4/outputs/V4.1.zip::full/V4.1/V4.1_screen.json, stats.auc_candidate` | KHỚP |
| 49 | Ensemble V4.4 có AUC làm tròn 0,95105158 | `version/Submit_V4/outputs/V4.4.zip::full/V4.4/V4.4_screen.json, stats.auc_candidate` | KHỚP |
| 50 | V6 residual_std so V3 ghi p=0,4304316259292692 | `version/Submit_V6/outputs/v6.zip::s6e11_v6/run_k6_csins/screening.csv, residual_std vs V3` | KHỚP |
| 51 | V6 EBM+Digit AUC 0,9511032488017716, thắng 3/5 fold và không qua gate | `v6.zip::s6e11_v6/run_k6_csins/screening.csv, simplex_EBM_Digit vs V3` | KHỚP |

<a id="technical"></a>
## Kiểm kỹ thuật và bảo toàn nguồn

**[Sự thật từ repo]** Lượt kiểm cuối có **244** checks, **244 PASS**, **0 FAIL**; **354** file nguồn/Step1 được bảo vệ, **0** file đổi hash. Nguồn: `verification_full.json`, check_count/passed_count/failed_count/protected_file_count.

Đã kiểm CSV có ID duy nhất, cùng thứ tự sample, schema `id,is_fraud`, prediction hữu hạn trong [0,1] cho hai input pin; đọc và kiểm hash các OOF dùng cho correlation; tính lại Spearman từ rank; kiểm rounds theo median pilot; kiểm liên kết Markdown, mục lục, số slide/Q&A/điều cần tránh, và khả năng đọc PNG. Chi tiết từng check nằm trong JSON, không dùng một dòng PASS cho phần chưa chạy.

Đã xem trực quan cả bốn PNG bằng công cụ xem ảnh; sửa ký tự số mũ không hiển thị trên footer hình fold thành `10^-6`, rồi render lại. Biểu đồ ghi rõ trục phóng to, weight không phải ablation, correlation không phải gain. Đây là kiểm hình thủ công, không phải test nội dung mô hình.

Lượt đầu được giữ tại [_evidence/full/verification_initial.json](_evidence/full/verification_initial.json): có lỗi dò public dùng dấu chấm trong khi nguồn viết dấu phẩy, liên kết đến log chưa được tạo, và thiếu nhãn suy luận ở lời hướng dẫn từ điển. Đã sửa/hoàn tất các phần ấy rồi chạy lại từ đầu; đây không phải lỗi metric được sửa thành số mới.

`Get-Command pandoc -ErrorAction SilentlyContinue` và `shutil.which("pandoc")`: **không tìm thấy pandoc** trong PATH. Bỏ qua DOCX theo prompt; không cài thêm gì.

Lệnh chạy (PowerShell; đặt `$pyExplain` thành đường dẫn Python có numpy/pandas/Pillow của môi trường):

```powershell
& $pyExplain reports/explain_v1_v51/figures/make_figures.py
& $pyExplain reports/explain_v1_v51/_evidence/full/verify_full_package.py
& $pyExplain reports/explain_v1_v51/_evidence/full/package_bundle.py
```

Kết quả đóng gói và CRC được ghi riêng trong [_evidence/full/bundle_verification.json](_evidence/full/bundle_verification.json). Danh sách đường dẫn tuyệt đối ở [_evidence/full/created_paths_final.txt](_evidence/full/created_paths_final.txt). Các file bằng chứng này được tạo sau khi kiểm nội dung, tránh tự kiểm hash của chính log đang ghi.

<a id="limits"></a>
## Điều log này không chứng minh

**[Kiến thức nền]** Kiểm đúng số trong JSON khác với tái huấn luyện và tái xác nhận giá trị tổng quát hóa. Một source có vòng cross-fit không tự chứng minh mọi tầng đều độc lập.

**[Sự thật từ repo]** Không chạy lại training V1/V3/V5.1, không recompute AUC legacy, không kiểm private từ nhãn test, không tạo OOF mới cho full policy/B và không tái chạy mọi nhánh thử nghiệm. Các nguồn chỉ có báo cáo ngoài workspace vẫn được gắn nhãn thiếu ZIP.

**[Suy luận]** Bước kiểm chứng có giá trị tiếp theo là validation policy ngoài toàn bộ fit, không phải tăng số chữ số thập phân trong báo cáo. Xem [05](05_limitations_and_future.md) và [08](08_inconsistencies_and_gaps.md).
