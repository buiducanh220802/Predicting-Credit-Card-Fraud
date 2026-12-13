# Nguồn theo slide

Các đường dẫn dưới đây tính từ `D:/Antigravity_S6E11`, trừ Downloads ghi tuyệt đối.
Cell được đánh số từ 0, gồm cả Markdown. `ZIP::member` là member đã đọc trong archive.
Số trong slide là kết quả đã lưu, không phải một lần training mới.

| Mã | Nguồn gốc và phần dùng |
|---|---|
| S01 | `outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb`, cells6,12,14,16,20: feature, GLM/cây, rank blend 45/35/20 |
| S02 | `outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb`, cells4,6,9,11,13,15,17,19: data/key/TE, base models, offset, meta, calibration |
| S03 | `references/V5_01_Full_Refit.ipynb`, cells3,5,7,8,10,11,12: seed/config, bank, feature, pilot, full refit, phối và Platt |
| S04 | `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`; đọc lại tại `reports/explain_v1_v51/_evidence/full/facts.json`, `data_profiles`. Bản sao để compile/tra biểu đồ trong `data/source_facts.json` |
| S05 | `outputs/v3_to_v51_lineage_20261213/sources/v3_manifest_original.json` và `V3_final_ensemble_summary_original.json`: members, weights, OOF, fold scores. Correlation tính lại từ `C:/Users/ADMIN/Downloads/research_v3.zip::research_v3/checkpoints/v3_final_artifacts/*_oof.npy` |
| S06 | `outputs/v3_to_v51_lineage_20261213/sources/V1_README_original.md` và `V3_README_archived_as_V2_original.md`, §2: public V1=0,95069 và V3=0,95092 |
| S07 | `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/refit.json` và `rounds_5fold.csv`: full rows/seeds/rounds và pilot |
| S08 | `version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb`, cell0: public V5.1=0,95123 |
| S09 | `version/Submit_V4/outputs/V4.1.zip::full/V4.1/V4.1_screen.json` và tương tự V4.2/V4.3/V4.4: `stats.auc_candidate`, baseline và passed |
| S10 | `reports/V1_V3_V51_Canonical_Flow_20261213.md`; `outputs/v3_to_v51_lineage_20261213/lineage_audit.json`: naming, artifact lineage và giới hạn validation |
| S11 | `version/Submit_V6/outputs/v6.zip::s6e11_v6/run_k6_csins/screening.csv`: `simplex_EBM_Digit` so `V3`, AUC=0,9511032488017716, fold_wins=3, passes_v5_rule=False |
| S12 | `reports/explain_v1_v51/05_limitations_and_future.md`, `08_inconsistencies_and_gaps.md`, `99_verification_log.md`: hạn chế và những phần chưa xác minh |

## Nguồn theo vị trí trình bày

| Slide | Bằng chứng và cách đọc |
|---|---|
| 1 | S01–S03, S10: subject và luồng đã chốt |
| 2 | S04: toàn bộ số dòng/nhãn, 24 biến đầu vào sau bỏ id/y; kiểm missing/duplicate ID |
| 3 | Kiến thức nền, số ví dụ tự tạo, không gán cho một run |
| 4 | S10 naming và cùng byte submission; S05 members |
| 5 | S01 cell20, S05 legacy OOF, S06 public |
| 6 | S01 cells6,14; S02 cells6,9,11, phép cộng 60+2+3+4=69 |
| 7 | S05 members và S02 base cells9–15 |
| 8 | S02 cell17, S10 validation scope. OOF base chưa bảo đảm nesting toàn hệ |
| 9 | S05 mean_weights. Weight không thay ablation gain |
| 10 | S05 v1_folds/win_folds/final_oof_auc/v1_ens_oof_auc |
| 11 | S03 cell12 giữ OOF bank và thay test, cell5 dùng để phối/calibrate |
| 12 | S03 cells5,10–12; S07 median pilot ×1,10 và full rounds |
| 13 | S05 OOF, S06/S08 public. Để thiếu OOF policy V5.1, không đặt bằng 0 |
| 14 | S09 và S11, giữ đúng baseline/gate |
| 15 | S10/S12. Hướng tiếp là suy luận, chưa thực hiện trong lượt tạo slide |
| Phụ lục A | S01/S02: key/feature; số ví dụ tự đặt |
| Phụ lục B | S02 cell6: m-estimate và scope; nhóm 10 dòng trong ví dụ tự đặt |
| Phụ lục C | S02/S03: ES/pilot; 400/50/450 là ví dụ tự đặt |
| Phụ lục D | S02 cells17,19; S03 cells5,12: meta-score và Platt |
| Phụ lục E | S03/S07: params, seeds, rounds. Không diễn giải params là tối ưu đã chứng minh |
| Phụ lục F | S04/S05: correlation rank tính từ toàn OOF gốc, màu miền 0,960–1 |
| Phụ lục G | S10–S12: các khoảng trống còn lại |

## Những điều bộ slide giữ nguyên phạm vi

- Chưa có OOF riêng xác nhận gain của toàn policy full refit V5.1.
- Meta cross-fit dùng fixed base OOF bank, không gọi nested end-to-end tuyệt đối.
- Platt slope dương bảo toàn thứ hạng của cùng score.
- Chưa xác nhận cột 0,94843 là private từ ảnh thiếu header.
- Bank prediction lịch sử khác fitted model dùng để predict giao dịch mới bất kỳ.
- Public tăng là kết quả đã ghi, chưa chứng minh gain private hay ý nghĩa thống kê ngoài protocol.

Các PNG trong `images/` sao nguyên byte từ `reports/explain_v1_v51/figures/`.
Các chart chính trong slide dùng CSV/TikZ, không cần ảnh từ Internet hoặc dịch vụ ngoài.
