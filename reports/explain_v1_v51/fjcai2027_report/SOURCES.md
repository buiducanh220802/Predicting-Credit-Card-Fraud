# Nguồn cho bản báo cáo theo mẫu FJCAI2027

Mục lục: [Nội dung](#content) · [Điểm và biểu đồ](#metrics) · [Truy nguyên](#provenance).

<a id="content"></a>
## Nội dung báo cáo

| Phần | Nguồn chính |
|---|---|
| Phạm vi và tên phiên bản | `reports/V1_V3_V51_Canonical_Flow_20261213.md`, lineage audit |
| Dữ liệu | `data/*.csv`, số đọc lại trong `evidence/facts.json`, data_profiles |
| V1 | `evidence/notebooks/V1_Frozen_original.ipynb`, cells2,4,6,8,10,12,14,16,20,26 |
| V3 | `evidence/notebooks/V3_Research_archived_as_V2_original.ipynb`, cells4,6,7,9,11,13,15,17,19,21 |
| V5.1 | `evidence/notebooks/V5_01_Full_Refit.ipynb`, cells3,5,7,8,10,11,12,15,17 |
| Hạn chế | `reports/explain_v1_v51/05_limitations_and_future.md` và `08_inconsistencies_and_gaps.md` |
| Kiểm nguồn cũ | `reports/explain_v1_v51/99_verification_log.md` |

Cell đánh số từ 0, gồm Markdown. Ba notebook được sao nguyên byte vào evidence để tra.
Các nguồn được tham chiếu bằng khóa trong `references.tex`, không tạo tác giả công bố giả.
V6 notebook dùng xác nhận public cũng có bản sao trong `evidence/notebooks/`.

<a id="metrics"></a>
## Kết quả và biểu đồ

- OOF V1/V3, fold scores, weights: manifest/summary V3 trong `evidence/`.
- Public V1/V3: hai README gốc trong `evidence/`, mục 2.
- Public V5.1: `version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb`, cell0.
- Rounds: `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/refit.json`,
  `rounds_5fold.csv`; bản đọc lại ở facts.json.
- V4: `version/Submit_V4/outputs/V4.x.zip::full/V4.x/V4.x_screen.json`.
- V5.2: `version/Submit_V5/Output/V5.2.zip::s6e11_v5/full/residual/pair_screen.json`.
- V6: `version/Submit_V6/outputs/v6.zip::s6e11_v6/run_k6_csins/screening.csv`.
- Tương quan: tính lại từ OOF arrays gốc, `facts.json` giữ matrix và sai số so bản lưu.
- Test-only diagnostics: `outputs/v51_model_analysis_20261212/audit.json`, không phải AUC mới.

Các member ZIP gốc của screen/refit được trích nguyên byte vào `evidence/screens/` và
`evidence/refit/`; provenance và hash ở `verification/template_provenance.json`.
JSON test audit có bản sao `evidence/test_prediction_audit.json`.

CSV trong `data/` là backing data của hình native PGFPlots/TikZ. Các ví dụ AUC/TE trong
văn bản được ghi rõ là ví dụ tự tạo, không gán thành kết quả run.

<a id="provenance"></a>
## Truy nguyên template và bộ báo cáo

`FJCAI2027-Template.zip` có SHA-256:

```text
6704840815c757a70c051cddeb89cc7b35a41995a8ce40d72d16aa79efae2bfe
```

IEEEtran.cls và template `.tex` được đối chiếu byte với member ZIP.
Các điều chỉnh preamble được liệt kê trong `TEMPLATE_CHANGES.md`.

Các nguồn ngoài ZIP vẫn có đường dẫn workspace để tra, còn mọi file cần compile nằm
trong project. Receipt compile và kiểm ZIP ở `verification/`.
