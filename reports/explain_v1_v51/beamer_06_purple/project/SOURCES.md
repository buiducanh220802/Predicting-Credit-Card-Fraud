# Nguồn theo ký hiệu trong slide

Mục lục: [Nguồn](#source) · [Phạm vi](#scope).

<a id="source"></a>
## Nguồn S01–S12

Đường dẫn tính từ `D:/Antigravity_S6E11`, trừ Downloads ghi tuyệt đối. Cell đánh số từ 0,
tính cả Markdown. Nguồn dàn ý quyết định nội dung là `reports/explain_v1_v51/06_presentation_kit.md`.

| Mã | Nguồn chính |
|---|---|
| S01 | `outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb`, cells6,12,14,16,20 |
| S02 | `outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb`, cells2,4,6,9,11,13,15,17,19 |
| S03 | `references/V5_01_Full_Refit.ipynb`, cells3,5,7,8,10,11,12 |
| S04 | `data/*.csv`; `reports/explain_v1_v51/_evidence/full/facts.json`, data_profiles và correlation đã tính lại. Bản backing facts được sao ở `data/source_facts.json` |
| S05 | `outputs/v3_to_v51_lineage_20261213/sources/v3_manifest_original.json`, `V3_final_ensemble_summary_original.json`, weights, OOF, fold AUC. Các OOF gốc theo manifest trong research_v3.zip |
| S06 | README V1/V3 trong cùng thư mục sources, mục 2, public 0,95069 và 0,95092 |
| S07 | `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/refit.json` và `rounds_5fold.csv` |
| S08 | `version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb`, cell0, public V5.1 0,95123 |
| S09 | `version/Submit_V4/outputs/V4.x.zip::full/V4.x/V4.x_screen.json`, stats.auc_candidate |
| S10 | `reports/V1_V3_V51_Canonical_Flow_20261213.md`; `outputs/v3_to_v51_lineage_20261213/lineage_audit.json` |
| S11 | `version/Submit_V6/outputs/v6.zip::s6e11_v6/run_k6_csins/screening.csv`, simplex_EBM_Digit so V3 |
| S12 | `reports/explain_v1_v51/05_limitations_and_future.md`, `08_inconsistencies_and_gaps.md`, `99_verification_log.md` |

<a id="scope"></a>
## Phạm vi giữ trong nội dung

- V1/V3 có OOF legacy được lưu; V5.1 chưa có OOF riêng xác nhận toàn full-refit policy.
- Meta cross-fit trên bank cố định còn giới hạn về tính độc lập toàn pipeline.
- Calibration slope dương bảo toàn thứ hạng cùng score.
- Trọng số không phải ablation gain. Tương quan không tự chứng minh AUC gain.
- Ảnh có 0,94843 thiếu header, chưa gán thành private.
- Các ví dụ AUC và đường sigmoid là minh họa kiến thức nền, được ghi rõ trên slide.

Hai bảng `kit_mapping.json` và `KIT_MAPPING.md` liên kết từng frame với đúng hàng trong kit.
Tên/các số liệu về bảo hiểm trong PDF mẫu không được lấy làm bằng chứng cho dự án S6E11.
