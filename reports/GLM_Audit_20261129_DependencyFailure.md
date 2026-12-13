# Audit GLM — lần chạy dừng ở dependency preflight (29/11/2026)

ZIP được gửi **chưa có kết quả đánh giá mô hình**. Notebook dừng trước khi train vì thiếu
`interpret-core==0.7.2` và `pytabkit==1.8.0`, trong khi cell cấu hình đặt
`INSTALL_MISSING = False`. Không có bằng chứng tăng/giảm ROC-AUC hay lý do để loại feature.
Mốc Public **0,95219** vẫn là kết quả Champion lịch sử do người dùng cung cấp.

## Bằng chứng từ lần chạy

- File nhận: `C:/Users/ADMIN/AppData/Local/Temp/gm_v2_audit_results.zip`, 671 byte.
- SHA-256: `c5813545c17656817db063677b2c54750b488845ed9626a14b59765d4b3894f5`.
- ZIP chỉ có `preflight_failure.json` và `experiments_log.csv`.
- JSON ghi `status=failed`, `model_fitting_started=false`.
- Log có một dòng: mode `smoke`, seed 2027, stage `dependency_preflight`, status `failed`.
- `data_kind=real` là nhãn cấu hình. Lần chạy chưa tới bước kiểm tra input, nên chưa xác
  minh được số hàng, ID, nhãn hay nguồn dữ liệu từ ZIP này.
- Không có OOF, metric từng fold, control, ablation hoặc submission để phân tích.

Bản sao nguyên byte được lưu tại
`outputs/audit_review/20261129_dependency_preflight/gm_v2_audit_results_original.zip`.

## Giả thuyết và bản sửa kỹ thuật

**H_DEP_BOOTSTRAP_GLMAUDIT_20261129:** cờ cài đặt bị khóa False khiến source v2 dừng
ngay khi phát hiện package còn thiếu. Đối chứng là notebook audit GLM nguyên trạng.
Thay đổi duy nhất liên quan đến lần chạy Kaggle là cho phép bootstrap cài package còn
thiếu; không thay thuật toán, weights, seed/fold, feature hay selection rule.

Notebook bàn giao: `notebooks/16_GM_V2_Audit_DependencyFix.ipynb`.

- Cell cấu hình tự bật `INSTALL_MISSING` khi có cả `/kaggle/input` và `/kaggle/working`.
- Giữ bootstrap versions của v2; không yêu cầu nâng các module đã hiện diện.
- Bổ sung rào local: CPU, chỉ `smoke_inputs/`, smoke-only, budget 300 giây; smoke rows
  tối đa 4096. Dữ liệu smoke hiện có 4096 train và 512 test. Không cài package local.
- Source v2, audit runner và selection rule nhúng giữ nguyên byte; hash được đối chiếu.
- Không sửa file nào trong `GLM/`, `references/` hoặc các CSV gốc.

Metric kỹ thuật cần xác nhận trên Kaggle: import thành công các package, vượt dependency
preflight, rồi hoàn tất smoke thật. Nếu đã cài/import được mà vẫn lỗi preflight, cần đọc
traceback mới để bác bỏ hoặc thu hẹp giả thuyết. Chưa đặt metric AUC cho bản sửa môi trường.

## Kiểm chứng local và giới hạn

| Phần | Kết quả thực tế |
|---|---|
| Notebook 00 trong process CPU mới | PASS, 7,318 giây, 512 ID |
| Đọc lại ba CSV của notebook 00 | PASS: đủ/duy nhất/đúng thứ tự ID, hai cột, finite [0,1], công thức A/B và ứng viên probability khớp trong 2e-15 |
| Cú pháp bốn code cell notebook 16 | PASS |
| Source v2/audit/rule nhúng nguyên byte | PASS |
| Routing bootstrap trong môi trường Kaggle mô phỏng | PASS: bản gốc tái hiện lỗi; bản sửa gọi pip với đúng hai package còn thiếu |
| Không gọi pip khi module đã có — mô phỏng | PASS |
| Rào local CPU/smoke và từ chối control | PASS |
| Smoke thực thi notebook 16 trong process mới | **CHƯA PASS**: exit 1 sau 0,976 giây tại cell 3 vì local thiếu SciPy |
| Cài package thật, EBM/RealMLP/boosting và train audit | **Chưa chạy**; local còn thiếu SciPy, sklearn, torch và các thư viện mô hình |

Các nhánh mô phỏng chỉ kiểm tra định tuyến bootstrap; không kiểm tra tải/cài package,
khả năng tương thích runtime, GPU hoặc hiệu năng mô hình. Không dùng mock estimator.

Lệnh đã chạy, từ thư mục project, bằng Python bundled tại
`C:/Users/ADMIN/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe`:

```powershell
python notebooks/run_smoke.py
python notebooks/run_smoke.py notebooks/16_GM_V2_Audit_DependencyFix.ipynb
python outputs/audit_review/20261129_dependency_preflight/smoke_verify_bootstrap.py
```

Chi tiết kiểm tra được lưu trong `smoke_integrity_check.json` và
`smoke_bootstrap_verification.json` tại thư mục audit_review nêu trên.

## Chạy lại trên Kaggle

1. Import notebook 16; gắn input cuộc thi có train.csv, test.csv, sample_submission.csv.
2. Bật **Internet ON** để cài package còn thiếu. Giữ `AUDIT_MODE="smoke"`, Run All.
3. Khi smoke thật hoàn tất, đổi `AUDIT_MODE="control"`, giữ folds `[0]`; chọn GPU và Run All.
4. Sau khi control hoàn tất, chạy `AUDIT_MODE="screen"` trên cùng output/cache.
5. Gửi lại `/kaggle/working/gm_v2_audit/gm_v2_audit_results.zip`. Giữ full checkpoints
   trên Kaggle nếu cần resume; ZIP kết quả không chứa các cache L1 lớn.

Một fold chỉ phủ 1/3 OOF. Screen fold 0 chưa thay thế Outer3 và seed xác nhận đã đăng ký.
Đây vẫn là audit Review v2; chưa xác nhận Review v2 tái lập CSV Public 0,95219.
