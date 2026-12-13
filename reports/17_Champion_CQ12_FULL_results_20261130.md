# Kết quả FULL Champion + CQ12 — 30/11/2026

**Quyết định: không nâng CQ12 lên thay Champion. Giữ Champion_final gốc có Public 0,95219.**

CQ12 tăng nhẹ các metric OOF/holdout nhưng không đạt mức tăng AUC tối thiểu đã đăng ký.
Public do người dùng báo cáo cũng thấp hơn đối chứng. Đây là kết luận cho cấu hình
CQ12 thêm đồng thời vào XGB và CatBoost đã thử, không phải bằng chứng mọi feature
phân vị đều vô ích.

## 1. File nào thực sự được nộp?

Người dùng xác nhận `submission.csv` đạt Public **0,95218** và
`submission_candidate_cq12_full_refit.csv` đạt **0,95216**.

| File / mô hình | Public hiển thị, do người dùng cung cấp |
|---|---:|
| Champion_final gốc trong GLM | **0,95219** |
| submission.csv = Champion được train lại | 0,95218 |
| CQ12 candidate | 0,95216 |

`submission.csv` và `submission_champion_reproduced_full_refit.csv` trùng nguyên byte:
SHA-256 `923883e3fb37a1afe23f50cc35c8987525f6b66a6daa1549a6aceeb109ab84fe`.
Summary ghi `selected_model=control` và `historical_test_only_inputs=[]`.
Do không gắn CSV Champion lịch sử, fallback là bản train lại, không phải CSV gốc
SHA `ee4d6807551f0567a609157282434bfedbdcfe60219070adf0fba419d11ebb14`.

CQ12 có SHA khác: `4d420b6d7c3d4b3e6a2c8c931fe2555bca8bf6c39f5c1a618e9986dfb28bb41c`.
Vì vậy, mức giảm Public hiển thị 10 ppm giữa Champion gốc và `submission.csv` không
phải tác động của CQ12. So riêng CQ12 với control, chênh lệch hiển thị là **−20 ppm**.
Không có điểm chưa làm tròn, nhãn test hoặc Private score để suy luận xa hơn.

## 2. OOF và holdout tính lại từ từng dòng

| Đánh giá | Control train lại | CQ12 | Delta AUC |
|---|---:|---:|---:|
| OOF pooled — 699.960 hàng | 0.9507530473 | 0.9507576175 | **+4,570 ppm** |
| OOF fold 0 | 0.9525460593 | 0.9525550788 | +9,020 ppm |
| OOF fold 1 | 0.9500673000 | 0.9500697300 | +2,430 ppm |
| OOF fold 2 | 0.9496686140 | 0.9496723251 | +3,711 ppm |
| Holdout riêng — 104.994 hàng | 0.9510308992 | 0.9510373087 | **+6,409 ppm** |

Macro delta qua ba fold là **+5,054 ppm**. Cổng đã khóa yêu cầu pooled >=30 ppm và
macro >=20 ppm; CQ12 không đạt hai điều kiện này. Bảy điều kiện còn lại đều đạt:
coverage đầy đủ, cả ba fold dương, OOF/holdout LogLoss và AP không suy giảm, holdout
AUC dương. Notebook đã chọn đúng control theo quy tắc đã đăng ký.

OOF LogLoss giảm từ 0.0441242674 xuống 0.0441200705 (delta −0.0000041969),
AP tăng từ 0.5334677198 lên 0.5335655863, Brier giảm từ 0.0106964714 xuống
0.0106949738. Mức tăng thực tế vẫn nhỏ; không đổi cổng để chọn lại sau khi nhìn kết quả.

Phân tích paired placement/DeLong **post-hoc, cố định fitted scores** cho khoảng 95%
của delta OOF **[−6,291; +15,431] ppm**, holdout **[−23,410; +36,229] ppm**.
Các khoảng này chứa 0 và chưa bao gồm bất định do refit/chọn mô hình. Training folds
chồng lấn; holdout dùng lại cùng bộ nhãn/EDA lịch sử. Không coi 3 fold dương và
holdout là bốn xác nhận độc lập hoặc bằng chứng chắc chắn cải thiện trên test.

## 3. Kiểm tra dữ liệu và source

Đã tính lại metric bằng đếm placement trên positive–negative pairs và nhóm score,
không dùng helper metric của notebook làm bằng chứng duy nhất. Sai khác lớn nhất
với kết quả báo là **3,33e−16**, ở mức số học.

- OOF đủ 699.960 ID duy nhất; ID, nhãn và fold khớp assignment, nhãn/ID khớp
  `data/train.csv` chính thức trong workspace. Tổng positive 11.689.
- Holdout đúng 104.994 ID, 1.753 positive; khớp cờ holdout, nhãn gốc, không trùng ID.
- Ba CSV submission đủ 299.984 ID, đúng thứ tự `data/sample_submission.csv`, đúng
  hai cột id/is_fraud, xác suất finite trong [0,1].
- Ba hash source Champion và runtime hash `beaf5d5b...519b4ae` khớp notebook bàn giao.
  Các context CQ12, shrink/clip, weights, seeds/folds và thresholds khớp đăng ký.
- Môi trường được log: Tesla T4, Python 3.13.16, NumPy 2.1.3, pandas 2.3.3,
  sklearn 1.6.1, torch 2.11.0+cu130, XGBoost 3.4.1, LightGBM 4.6.0,
  CatBoost 1.2.10, interpret-core 0.7.2, pytabkit 1.8.0.

Đã đối chiếu độc lập mapping file, hash, source/config/gate bằng một reviewer chỉ đọc.
Không train hoặc chạy lại mô hình tại local trong lượt phân tích này. ZIP không có
timing/checkpoint từng branch, nên không xác minh lại toàn bộ provenance của fit
ngoài mức source/config và artifact từng hàng.

## 4. EDA và thay đổi xếp hạng

Trong nhóm 0 cờ, within-group delta AUC là **+10,883 ppm**; nhóm có cờ là **+6,003 ppm**.
Các delta within-group không cộng trực tiếp thành pooled delta.

Phân rã theo positive anchor, có so sánh cả với negatives ngoài nhóm, cho đóng góp
toàn cục **+3,991 ppm** từ fraud 0 cờ và **+0,579 ppm** từ fraud có cờ; tổng đúng
**+4,570 ppm**. Điều này phù hợp hướng nhắm vào fraud ít dấu hiệu, nhưng lợi ích
tuyệt đối quá nhỏ. Đây là mô tả delta của scores hiện tại, không là bằng chứng nhân quả
hoặc kết quả xác nhận mới.

Trên test, CQ12 rất gần control: Spearman **0,9999923**, mean |delta logit| **0,0051024**,
đổi **6/3.000** ID trong top 1%. Control train lại so Champion gốc: Spearman
**0,9999738**, mean |delta logit| **0,0140208**, đổi **11/3.000** ID top 1%.
Code khớp nhưng dự đoán không trùng nguyên byte. Chưa có đối chứng cô lập để gán
chênh lệch Public 10 ppm cho phần cứng, thư viện hoặc một nguồn ngẫu nhiên cụ thể.

## 5. Bước tiếp theo có thể dùng lại kết quả đã train

Hiện chỉ có delta ensemble của hai nhánh CQ12 cùng lúc. Chưa tách được CQ12 giúp
XGB, CatBoost hay hai nhánh bù trừ nhau. Prediction cache đã có trên Kaggle có thể
trả lời câu hỏi này và cho phép dùng lại L1, không cần train lại chỉ để phân tích.

Nếu còn output `runs/`, thêm cell Python dưới vào notebook đã chạy để đóng gói riêng
prediction/manifest cần thiết. Cell chỉ đọc và nén file, không train hoặc submit:

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

base = Path('/kaggle/working/champion_cq12')
manifest = json.loads((base / 'run_manifest.json').read_text())
assert manifest['run_key'] == 'd42f30bcea1dfb375279fd798038f885363b4234cd9cf02fdadcdd14039b4e5c', 'Different run; keep runs separate.'
run = base / 'runs' / manifest['run_key']
names = {
    'control_off_xgb_ext36.npz', 'candidate_off_xgb_cq12.npz',
    'control_off_cat_ext36.npz', 'candidate_off_cat_cq12.npz',
    'scope_manifest.json', 'l1_predictions.npz', 'complete_predictions.npz',
}
files = [p for p in run.rglob('*') if p.is_file() and p.name in names]
if not files:
    raise FileNotFoundError('Prediction cache is absent; preserve current results.')
target = Path('/kaggle/working/cq12_reuse_predictions.zip')
with ZipFile(target, 'w', compression=ZIP_DEFLATED) as z:
    z.write(base / 'run_manifest.json', 'run_manifest.json')
    for p in files:
        z.write(p, str(p.relative_to(base)))
print(target, 'files:', len(files))
```

Chưa chọn biến thể XGB-only/CAT-only hay chỉnh weights; cần đọc đúng prediction từng
nhánh và scope trước. Mọi phân tích tiếp theo trên các nhãn đã xem vẫn là development,
không biến holdout hiện tại thành một xác nhận độc lập mới.

## Bằng chứng tái lập

Nguồn nhận: `C:/Users/ADMIN/Downloads/champion_cq12_results.zip` (60.829.292 byte),
SHA-256 `c5efe39903cfc114c7e86e455e2d6242b025e7f548773ba982ca87a1af702dc1`.
Bản sao nguyên byte và các bảng tính lại nằm trong
`outputs/17_champion_context_quantiles/results_20261130/`.

Lệnh: Python bundled chạy `outputs/17_champion_context_quantiles/results_20261130/analyze_results.py`.
Hoàn tất khoảng 38,7 giây; chỉ đọc/phân tích dữ liệu, không fit model.
Chi tiết: `analysis_summary.json`, `recomputed_metrics_by_fold.csv`,
`group_delta_attribution.csv`, `test_prediction_comparison.csv`.
