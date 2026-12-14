# Nguồn gốc và luồng chuẩn từ Frozen V1 đến V5.1

Ngày xác minh: 13/12/2026. Phạm vi: truy nguồn code, checkpoint và CSV của bản
`submission_v5_full_refit.csv` đã hỏi. Không mở thí nghiệm hoặc huấn luyện mới.

**Luồng lịch sử có bằng chứng là Frozen V1 → nghiên cứu V3 → V5.1 full refit.**
V3 trong thư mục nghiên cứu được đổi nhãn thành **V2 trong gói phát hành**;
hai tên này chỉ cùng một bản submission. V4 là các nhánh thử nghiệm từ V3,
không phải một tầng phải chạy qua để tới V5.1.

## 1. Bằng chứng mới tìm được

Trong các lượt trước, workspace không chứa raw frozen bank V3. Lần này đã tìm thấy
hai gói gốc ngoài workspace:

- `C:/Users/ADMIN/Downloads/research_v3.zip`: nghiên cứu, script, log, OOF/test và manifest V3.
- `C:/Users/ADMIN/Downloads/S6E11_Three_Submitted_Solutions_Archive.zip`: notebook/CSV V1,
  V3 được đặt nhãn V2 và Grandmaster.

Đã chép nguyên byte các notebook và tài liệu nhỏ có liên quan vào
[thư mục nguồn](../outputs/v3_to_v51_lineage_20261213/sources/), chỉ đọc các array lớn từ ZIP.
Không chạy code được trích xuất và không sửa gói gốc.

`final_release/V2/README.md` ghi rõ nguồn là `research_v3/`, notebook gốc có tên
`S6E11_Fraud_Detection_Grandmaster_V3.ipynb`. Hai CSV dưới đây giống **nguyên byte**:

```text
research_v3.zip
  research_v3/submission_v3.csv

S6E11_Three_Submitted_Solutions_Archive.zip
  final_release/V2/submission.csv

SHA-256 cả hai:
2cfae2ca1787437e9739e53cc0d57b7387e85f6eca3d68b78fe3e1e8f8c197bf
```

Đây là bằng chứng nhận diện phiên bản, không phải suy luận chỉ từ tên hoặc điểm LB.

## 2. Sơ đồ dòng phát triển

```mermaid
flowchart TD
    D["Dữ liệu cuộc thi: 24 feature và nhãn train"] --> V1["Frozen V1: GLM + LGB + XGB, rank blend"]
    V1 -. "Nền phương pháp, phân tích lỗi và đối chứng" .-> V3["Nghiên cứu V3, được đóng gói tên V2"]
    E["Các thử nghiệm E0–E7: group-relative, frequency, GLM, cây nông"] --> V3
    D --> V3
    V3 --> C["10 thành viên: OOF/test + clean GLM margins + manifest"]
    C --> V5["V5.1: học meta từ OOF V3, refit base models trên 100% train"]
    D --> V5
    V5 --> S["submission_v5_full_refit.csv"]
    V3 --> V4["V4.1–V4.4: các nhánh thử thay một thành phần"]
    V4 -. "Không là input của V5.1" .-> NOTE["Baseline V3 được giữ"]
```

Mũi tên V1 → V3 biểu thị phát triển phương pháp và dùng V1 làm đối chứng nghiên cứu.
V3 cuối không lấy prediction V1 làm một thành viên để tạo prediction cuối.
Tương tự, V5.1 không đọc checkpoint V4 hoặc Grandmaster.

## 3. Frozen V1 là gì và V3 kế thừa điều gì?

Nguồn gốc có notebook độc lập được lưu:
[V1_Frozen_original.ipynb](../outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb),
[README V1](../outputs/v3_to_v51_lineage_20261213/sources/V1_README_original.md).

V1 có ba họ dự đoán:

1. GLM/logistic regression với target encoding, spline và frequency.
2. LightGBM nông trên raw feature và các encoding nhiều độ phân giải.
3. XGBoost nông, trung bình ba seed 7/42/2026.

Tất cả tạo OOF trên `StratifiedKFold(5, shuffle=True, random_state=42)`.
V1 phối theo thứ hạng:

`score_V1 = 0.45 * rank(GLM) + 0.35 * rank(XGB_3seed) + 0.20 * rank(LGB)`.

CSV V1 là điểm rank percentile, mean khoảng 0,5. Nó có thể dùng để xếp hạng AUC;
không nên tự diễn giải đó là xác suất fraud đã được hiệu chuẩn.

V3 kế thừa các ý tưởng nền:

- Nhìn con số qua exact/int/decimal/digit keys.
- Mã hóa nhóm thành rủi ro có smoothing và cross-fitting.
- Kết hợp quan hệ cộng của GLM với phân vùng của cây.
- Giữ cùng 5-fold seed42 để có đối chứng cùng cách chia.
- Trung bình nhiều seed.

Những điểm V3 phát triển thêm:

- Spline uniform cho risk/velocity, spline quantile cho các biến khác.
- Khôi phục phần thập phân cẩn thận sau float32 và tạo nhóm TE riêng theo key.
- Các GLM A3/A4 có bagging 5 seed, A4 thêm nhóm digit/tương tác.
- GLM offset được tạo ngoài mẫu cho các cây residual.
- Thêm nhánh CatBoost và các cấu hình cây nông bổ sung.
- Chuyển từ ba thành viên với rank weights cố định sang 10 cột standardized logit,
  học simplex weights và dùng calibration.

Trong notebook V3 cuối, đường đọc `V1_OOF_PATH`/`V1_SUB_PATH` được kiểm bằng `exists()`
và dùng cho bootstrap/đối chiếu/biểu đồ. Khi không có V1, phần chẩn đoán này được bỏ qua;
training và inference V3 vẫn có luồng riêng từ raw CSV.

Do đó **không cần huấn luyện V1 rồi nạp model V1 để huấn luyện V3**. V1 là mốc nghiên cứu,
không phải một mô hình pretrained bắt buộc trong pipeline V3 cuối.

## 4. Vai trò của E0–E7 và các notebook tham khảo

[REFERENCE_AUDIT của V3](../outputs/v3_to_v51_lineage_20261213/sources/V3_REFERENCE_AUDIT_original.md)
ghi nhận Frozen V1, các thử nghiệm legacy E0–E7 và bảy notebook Kaggle tham khảo.
Đây là tài liệu nguồn lịch sử; các lời khẳng định về compliance hoặc statistical proof
trong bản gốc không tự trở thành kết luận kiểm chứng mới của lượt này.

Các bước có liên hệ cụ thể được audit ghi lại:

| Nhánh trước V3 | Ý tưởng được nghiên cứu | Đi vào kiến trúc V3 theo cách nào? |
| --- | --- | --- |
| E3.2 | `mrs_rel_mc`, `amt_rel_mc` | Thống kê tương đối theo merchant |
| E4.3 | Tần suất của khoảng 20 bin phân vị | Nhóm feature frequency cho cây |
| E5.1e | Kết hợp bộ feature nền và hai nhóm trên | Là đối chứng cây trước khi tinh chỉnh V3 |
| E6 | TE/tương tác bổ sung | Không tự đưa tất cả biến thể vào bản cuối |
| E7 GLM | Spline, CVV×auth, cờ tương tác, vectorized TE | Hướng phát triển các GLM V3 |
| E7 LGB nhiều seed | Bagging cấu hình cây với feature đã chọn | Hướng multi-seed cây V3 |

Audit cũng nêu notebook tham khảo `s6e11-what-worked-what-didn-t-lb-0-9526.ipynb`
là nguồn ý tưởng hữu ích về leading digits, cây 3–4 lá, GLM-offset và seed bagging.
Lượt này đọc audit và code V3 gốc, không kiểm lại toàn bộ bảy notebook tham khảo trên web;
vì vậy không khẳng định tác giả V3 đã tự nghĩ ra mọi ý tưởng từ đầu.

Điều xác định được trong predictor V3 cuối: 10 thành viên có code train từ raw competition
data; không có cột V1 prediction hoặc bank prediction của người khác trong danh sách MEMBERS.
Các script nghiên cứu gốc có thể yêu cầu V1 để so sánh; notebook phát hành cuối đã tách
phần so sánh V1 thành tùy chọn.

## 5. Tên V1/V2/V3/V5 cần dùng thế nào?

| Tên trong tài liệu | Thực chất | Cách gọi tránh nhầm |
| --- | --- | --- |
| Frozen V1 | Hệ ba mô hình rank blend ban đầu | V1 baseline |
| `research_v3` / `S6E11_Fraud_Detection_Grandmaster_V3.ipynb` | Hệ 10 thành viên simplex | V3 research |
| `final_release/V2` | Bản V3 research được đổi nhãn khi đóng gói ba submission | V3 research, tên phát hành V2 |
| `final_release/Grandmaster` | Hệ 7 mô hình/10-fold khác, chính là mốc A | Grandmaster A |
| `V4.1..V4.4` | Thử nghiệm thay một thành viên từ V3 | Nhánh thử V4 |
| `V5_01_Full_Refit.ipynb` | Refit hệ V3 trên 100% train, dùng OOF V3 học meta | V5.1 full refit |

Trong một bài trình bày, nên gọi thống nhất **V1 → V3 research → V5.1** và chỉ chú thích
một lần rằng V3 research có tên V2 trong archive. Không nên tạo một mô hình V2 riêng
đứng giữa V1 và V3 khi hai tên V2/V3 đang chỉ cùng artifact.

## 6. Luồng tính toán chuẩn từ raw data đến V5.1

Đây là luồng để giải thích predictor, độc lập với thứ tự các tên phiên bản:

```mermaid
flowchart TD
    A["1. Raw train/test/sample, kiểm ID và 24 feature"] --> B["2. Keys + target encoding + spline/one-hot/frequency"]
    B --> C["3. 5-fold train 10 base members, tạo OOF và test CV"]
    C --> D["4. Tạo frozen V3 bank và clean GLM margins"]
    D --> E["5. Học 5 bộ chuẩn hóa/simplex và calibration từ OOF V3"]
    D --> F["6. Pilot chọn rounds rồi refit base members trên 100% train"]
    A --> F
    F --> G["7. Prediction test mới của 10 thành viên, trung bình seed"]
    E --> H["8. Áp bộ trộn/calibration V3 lên test full refit"]
    G --> H
    H --> I["9. Kiểm ID/probability và xuất CSV V5.1"]
```

1. **Dữ liệu và feature.** Dùng 24 feature gốc; id/target tách riêng. Tạo keybank và feature
   GLM/cây theo recipe đã giải thích trong [báo cáo end-to-end](V51_EndToEnd_Explained_20261212.md).
2. **Train V3 theo CV.** Cùng 5 folds seed42; các biến đổi học từ dữ liệu/nhãn được fit trong
   phần được phép học. Tạo hai GLM, bốn cột LGB, hai XGB và hai CatBoost.
3. **OOF và margins.** Mỗi thành viên có vector OOF 699.960 dòng và test CV 299.984 dòng;
   lưu clean GLM margins từng outer fold để dùng cho offset và pilot.
4. **Bank V3.** Gồm đúng 20 array OOF/test, một NPZ margins và manifest mô tả thứ tự/SHA.
5. **Meta.** Học normalization/simplex trên OOF V3 và calibration từ score OOF; giữ quy tắc
   này làm đối chứng cho full refit.
6. **Full refit V5.1.** Chọn rounds=round(1,10×median pilot), tạo margin train ngoài mẫu,
   fit mô hình cuối trên 699.960 dòng.
7. **Trung bình seed.** B2/B3 trung bình probability rồi mới logit; các nhánh khác trung bình
   margin. B5 dùng bộ ba seed của B6; D1 cũng dùng ba seed, các nhánh còn lại dùng năm.
8. **Áp meta.** Dùng cùng OOF V3 để học lại bộ chuẩn hóa/trọng số; thay vector test CV bằng
   vector test full refit. Không dùng prediction train của full models giả làm OOF mới.
9. **Xuất.** `/kaggle/working/s6e11_v5/full/refit/submission_v5_full_refit.csv`.

Đánh giá legacy của V3 có việc chọn thành viên/phương pháp trên các OOF đã có; các giới hạn
meta-CV và lựa chọn đã ghi trong báo cáo trước vẫn áp dụng. Những dòng original nói
“strictly nested” hoặc “statistical proof” được lưu để truy nguồn, không được dùng ở đây
để khẳng định validation toàn pipeline hoàn toàn độc lập.

## 7. Để chạy lại, có cần chạy từ V1 không?

**Không.** Có hai đường vận hành khác nhau:

### Đường hiện có, ngắn và giữ đúng input lịch sử

```text
Competition CSVs + research_v3.zip gốc
                    ↓
references/V5_01_Full_Refit.ipynb
  đọc OOF/test V3 + margins + manifest
  học meta từ OOF
  chạy pilot và full refit
                    ↓
submission_v5_full_refit.csv
```

Gói mới tìm được đã có đủ 21 file frozen bank theo contract đọc input của V5.1. Đã kiểm
từng SHA và kích thước array, không chỉ nhìn tên ZIP. Không cần output V1, V4 hoặc GM.
V5.1 tự tìm `research_v3.zip` hoặc có thể đặt `V5_ARCHIVE` về đường dẫn input đó trên Kaggle.
Đây là mô tả cách sử dụng input; lượt này không chạy FULL hoặc thao tác Kaggle.

### Đường train mới hoàn toàn từ raw CSV

```text
Raw competition CSVs
       ↓
V3 notebook gốc: tắt checkpoint cache để train mới
       ↓
Xuất OOF/test/margins + manifest thành bank V3 mới
       ↓
V5.1 đọc bank mới, học meta và full refit
       ↓
CSV của lần huấn luyện mới
```

Notebook V3 độc lập có thể train từ CSV khi thiếu cache. Tuy nhiên, đã kiểm source:
**bản notebook phát hành gốc chỉ xuất submission, không có các lệnh NumPy save để tự
đóng gói lại toàn bộ frozen bank/manifest cho V5.1.** Vì vậy đường scratch cần một bước
export checkpoint tường minh; không nên hứa chỉ chạy nguyên hai notebook nối tiếp là đủ.

Đây là bước đóng gói artifact, không phải một mô hình V4 hoặc một vòng cải thiện mới.
Nếu train lại, metadata/OOF/SHA phải phản ánh array vừa tạo, không gắn manifest/SHA cũ.
Source V5.1 còn kiểm OOF đối chứng gần 0,95107708264; kết quả train lại lệch ngoài dung sai
sẽ bị từ chối và cần xem nguyên nhân. Không hứa prediction nguyên byte giống lịch sử
khi package/hardware đã thay đổi.

## 8. Bộ file chuẩn để đọc theo đúng thứ tự

| Thứ tự | File | Mục đích |
| --- | --- | --- |
| 1 | [V1_README_original.md](../outputs/v3_to_v51_lineage_20261213/sources/V1_README_original.md) | Hiểu baseline ba mô hình |
| 2 | [V3_REFERENCE_AUDIT_original.md](../outputs/v3_to_v51_lineage_20261213/sources/V3_REFERENCE_AUDIT_original.md) | Nguồn ý tưởng và thí nghiệm trước V3 |
| 3 | [V3_RESEARCH_STATE_original.md](../outputs/v3_to_v51_lineage_20261213/sources/V3_RESEARCH_STATE_original.md) | Các nhánh A/B/C/D được thử và chọn |
| 4 | [V3 notebook gốc, archive đặt tên V2](../outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb) | Code self-contained tạo hệ 10 thành viên |
| 5 | [v3_manifest_original.json](../outputs/v3_to_v51_lineage_20261213/sources/v3_manifest_original.json) | Bank chuẩn được V5.1 tiêu thụ |
| 6 | [V5_01_Full_Refit.ipynb](../references/V5_01_Full_Refit.ipynb) | Chuyển từ CV models sang full refit |
| 7 | [Giải thích V5.1 end-to-end](V51_EndToEnd_Explained_20261212.md) | Giải nghĩa kỹ thuật từng khối |

Các bản copy gốc chưa được chạy tại local. Cấu hình QUICK_RUN của notebook V3 gốc dùng
20k dòng, vượt cap smoke của workspace; không dùng cấu hình đó để chạy notebook tham chiếu
trên máy cá nhân.

## 9. Điểm số và giới hạn của so sánh

| Bản | CV được ghi trong nguồn | Public được ghi trong nguồn |
| --- | ---: | ---: |
| Frozen V1 | 0,9508988577291527 | 0,95069 |
| V3 research / release V2 | 0,9510770826396684 | 0,95092 |
| V5.1 full refit | Không có OOF riêng xác nhận policy full refit | 0,95123 |

V1→V3 thay feature, thành viên và cách ensemble. V3→V5.1 giữ kiến trúc chính,
tăng dữ liệu fit cuối và đổi/chốt chính sách số vòng. Không gán OOF V3 cho V5.1.

Source `v3_manifest.json` còn ghi một trường `auc` bên các file test NPY. Đó là metadata
OOF của thành viên được lặp lại, không phải AUC tính trên test. Test không có nhãn để
tính AUC local; audit lần này không tính metric từ metadata ấy.

## 10. Những liên kết đã được xác minh bằng dữ liệu

Fresh process `audit_lineage.py`: EXIT0, 85 checks PASS, khoảng 1,970 giây nội bộ,
không fit model/meta và không tính lại AUC.

- 11 notebook/tài liệu nguồn được copy đúng byte.
- Đủ 21 artifact frozen V3 khớp SHA manifest; 20 array đúng chiều dài, finite; B2/B3
  đúng thang probability. Metadata và thứ tự thành viên khớp SHORT của V5.1.
- CSV research V3 = release V2 nguyên byte, SHA `2cfae2ca...c197bf`.
- CSV GM trong release khớp pin A; CSV V5.1 trong ZIP khớp pin thành phần V5.1.
- Năm checkpoint margins của pilot V5.1 khớp **đúng byte array** với năm fold margins V3.
- Bảy hàm feature/encoder chung có AST giống nhau khi bỏ docstring: factorization,
  keybank, nhóm TE, encoder, GLM static, GLM TE block và tree feature builder.
- `fit_predict_glm` khác ở hook extra_pair tùy chọn của bộ thí nghiệm; TASK refit không dùng hook.
- `fit_simplex_logit_weights` giữ công thức gốc, V5.1 thêm kiểm convergence/finite sau optimizer.

Một chi tiết định danh CSV: `submission_v3_fold_average.csv` trong ZIP V5.1 không trùng byte
với CSV V3 nộp gốc. Đã căn đúng 299.984 ID, max probability difference chỉ
`1,4432899320127035e-15`, MAE `1,5915686681810074e-17`. Đây là tương đương số học rất sát,
không phải cùng file gốc nguyên byte. Dùng CSV research V3 hoặc release V2 để gọi đúng
“submission V3 gốc”; dùng SHA pin V5.1 đã xác nhận cho bài nộp full refit đang xét.

Evidence: [lineage_audit.json](../outputs/v3_to_v51_lineage_20261213/lineage_audit.json),
[audit_lineage.py](../outputs/v3_to_v51_lineage_20261213/audit_lineage.py).
Các input ZIP và source notebook/CSV lịch sử giữ nguyên. Lần script đầu có lỗi ngoặc,
đã sửa và chạy lại trong process mới; chỉ lần EXIT0 được ghi PASS. Không chạy notebook
tham chiếu, Kaggle API/CLI/browser, upload hoặc submit.
