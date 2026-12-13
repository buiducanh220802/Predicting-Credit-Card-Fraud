# Phân tích mô hình V5.1 full refit — 12/12/2026

**Cập nhật 13/12/2026:** đã tìm được `research_v3.zip` gốc trong Downloads và xác minh
đủ 21 artifact theo manifest. V3 research trùng bản release đặt tên V2. Xem
[luồng V1 → V3 → V5.1 đã xác minh](V1_V3_V51_Canonical_Flow_20261213.md).
Các ghi chú thiếu bank trong lượt 12/12 dưới đây là trạng thái tại thời điểm phân tích ban đầu;
lượt truy nguồn mới vẫn không huấn luyện hoặc tính lại OOF.

Submission được hỏi là `submission_v5_full_refit.csv`, được sinh bởi
`references/V5_01_Full_Refit.ipynb`. Đây là ensemble của 10 thành viên V3,
huấn luyện lại trên toàn bộ 699.960 dòng train. Phần thay đổi so với V3 nằm ở
cách refit và chọn số vòng, không bổ sung họ mô hình hay bộ feature mới.

Đã đọc notebook gốc, notebook bản sao trong `version/Submit_V5/Notebooks/`,
`V5.1.zip`, kết quả V3 lưu trong `v6.zip`, START_HERE và lịch sử thí nghiệm.
Hai notebook giống nguyên byte, SHA-256
`4260a0c925182ca39af7b347fca9c3a99755fbce927ed7b29ae3aa22920e87b0`.
CSV trong ZIP trùng nguyên byte với `kaggle_inputs/v51_refit_test.csv`, SHA-256
`10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816`.
Không có `runs/` trong workspace; các output lịch sử nằm ở `version/`,
`outputs_kaggle/`, `outputs/` và reports.

## Thành viên và cấu hình thực tế

| Thành viên | Mô hình | Thiết kế chính | Số vòng full refit | Seed test |
| --- | --- | --- | ---: | ---: |
| A3 | Logistic regression có spline và target encoding | Nhãn thành viên là A3, hàm GLM gọi variant `A1`, C=1,0; đồng thời tạo offset | Tối đa 600 iterations của solver | 5 |
| A4 | Logistic regression có spline, TE phong phú hơn A3 | C=0,5; thêm digit/leading-digit và khóa tương tác định trước | Tối đa 600 iterations của solver | 5 |
| B2 | LightGBM độc lập | depth=2, leaves=3, lr=0,03, min_child=80, lambda=2 | 2.800 | 5 |
| B3 | LightGBM độc lập | depth=2, leaves=4, lr=0,03, min_child=60, lambda=1 | 2.200 | 5 |
| B5 | Trung bình 3 seed của B6 | Cùng dự đoán từng seed với B6; không có fit thuật toán riêng | 376 | 3 |
| B6 | LightGBM dùng GLM offset | depth=2, leaves=4, lr=0,025, min_child=100, lambda=5 | 376 | 5 |
| C0 | XGBoost độc lập | histogram/lossguide, tối đa 3 leaves, lr=0,03 | 2.543 | 5 |
| C2 | XGBoost dùng GLM base_margin | histogram/lossguide, tối đa 5 leaves, lr=0,025 | 844 | 5 |
| D1 | CatBoost độc lập | depth=3, lr=0,03, L2=10, random_strength=1,5 | 3.611 | 3 |
| D2 | CatBoost dùng GLM baseline | depth=3, lr=0,025, L2=15 | 1.178 | 5 |

Năm seed là `(7, 42, 101, 777, 2026)`. B5 và D1 dùng `(7, 42, 2026)`.
Đã đối chiếu tập thành viên và kích thước từng array trong đủ năm checkpoint
`refit100_seed_*.npz`. Mười thành viên có độ phụ thuộc cao; đặc biệt B5 là tập
con của B6, không phải nguồn mô hình độc lập thứ mười.

`TASK='refit'` gọi `full_refit()` rồi return. Các tên EBM, ExtraTrees,
ranking và external trong code dùng chung không được thực thi ở bản này.
Không có neural network hoặc dữ liệu ngoài trong luồng V5.1 refit này.

## Dữ liệu và feature

Input có 24 feature gốc: 6 continuous, 7 count/time, 5 categorical và 6 cờ
boolean. `id` và `is_fraud` không được đưa vào raw feature dataframe.

Các cây nhận 69 cột: 24 cột gốc cộng 45 cột tạo thêm:

- 12 TE của phần nguyên/phần thập phân trên 6 biến continuous, alpha=100.
- 24 TE theo giá trị chính xác của các feature gốc, alpha=20.
- Hai biến tương đối theo merchant category: risk score trừ trung bình nhóm
  và amount chia median amount của nhóm cộng 1.
- Ba tần suất bin phân vị của amount, balance và distance.
- Bốn TE của phần đầu giá trị, alpha=50, trên amount/balance/hours/distance.

GLM có các biến tuyến tính chuẩn hóa, `log1p`, spline bậc ba, one-hot của
categorical và `cvv_retry_count × auth_method`, các cờ và tương tác cờ, TE,
frequency và biến tương đối theo merchant. Spline uniform có 10 knots cho
merchant risk/velocity; spline quantile có 7 knots cho sáu biến còn lại.
A4 mở rộng thêm các khóa digit và tương tác như merchant/auth, merchant/new
merchant, channel/VPN và tổ hợp sáu cờ.

TE được tính theo smoothed log-odds:

`logit((positive_count + alpha * prior) / (count + alpha))`.

Đối với dòng train, encoder bỏ nhãn của nhóm inner chứa dòng đó; với apply
rows, encoder chỉ dùng nhãn từ `fit_rows`. Scaler, knots, group statistics
và frequency được fit trên `fit_rows`. Factorization và danh mục category
dùng train+test nhưng không dùng nhãn; đây là xử lý transductive không nhãn,
cần phân biệt với target leakage.

Vai trò của thiết kế này: GLM học quan hệ cộng và đường cong trơn; TE học
rủi ro của các giá trị/nhóm; cây nông học tương tác còn thiếu. Sức mạnh của
hệ phụ thuộc nhiều vào chất lượng encoding và việc mẫu hiếm có lặp lại,
không chỉ vào độ sâu cây.

## GLM offset và ensemble

Các nhánh B5/B6/C2/D2 nhận một điểm xuất phát từ GLM. Về ý tưởng:

`logit cuối của nhánh = GLM margin + phần điều chỉnh từ cây`.

Trong full refit, margin của train được tạo bằng 5 inner folds, mỗi inner
fit dùng hai seed `(42, 2026)`. Margin test là trung bình năm GLM fit trên
toàn train. Cách làm này tránh dùng GLM vừa học một dòng để tạo offset
in-sample cho chính dòng đó. Tuy nhiên phân phối offset train từ mô hình
inner và offset test từ mô hình full vẫn có thể khác nhau.

Trước ensemble, B2/B3 được đổi từ probability sang logit với clip 1e-6;
các thành viên còn lại đã ở thang margin/logit. Điểm từng cột được chuẩn hóa
bằng mean/std trên phần meta train. Simplex chọn trọng số không âm,
tổng bằng 1, tối ưu binary cross-entropy có L2=1e-4; không tối ưu AUC trực tiếp.

Với mỗi meta fold f:

`s_f(x) = sum_j w_fj * (z_j(x) - mu_fj) / sd_fj`.

Test lấy trung bình `s_f` của năm meta folds. Cuối cùng logistic calibration
C=10 fit trên score OOF V3 và nhãn train chuyển score test thành xác suất.
Hệ số calibration bị kiểm tra dương nên đây là phép biến đổi đơn điệu:
bản thân calibration không cải thiện ROC-AUC của một score cố định.
Nó vẫn ảnh hưởng khi xác suất này được phối với mô hình khác.

Hàm fit simplex tối ưu thêm hệ số scale/intercept để tìm w nhưng `blend()`
chỉ xuất standardized weighted score, rồi dùng một calibration chung.
Vì vậy pooled OOF có thể chịu ảnh hưởng căn thang giữa các fold; không thể
chỉ nhìn số fold thắng để suy ra pooled AUC tăng.

Bảng trọng số V3 trong run V6 đã lưu cho giá trị trung bình dưới đây. Ngày 13/12,
manifest V3 gốc được tìm thấy cũng xác nhận các mean weights này. V5.1 ZIP không
lưu bảng meta riêng nên chưa xác nhận từng hệ số cuối của CSV V5.1 bằng bảng này.
Đây cũng không phải feature importance hay ablation.

| Thành viên | Trọng số trung bình V3 được lưu ở V6 |
| --- | ---: |
| A3 | 3,95% |
| A4 | 8,78% |
| B2 | 12,76% |
| B3 | 17,08% |
| B5 | 9,07% |
| B6 | 10,22% |
| C0 | 5,18% |
| C2 | 11,40% |
| D1 | 13,27% |
| D2 | 8,30% |

Không suy luận A3 ít quan trọng chỉ vì trọng số trực tiếp thấp: nó còn
cung cấp offset cho bốn thành viên. Các cột đã chuẩn hóa và tương quan cao
cũng làm tỷ trọng khác với đóng góp AUC khi loại một thành viên.

## Full refit thay đổi gì so với V3

V3 có năm outer folds. Các nhánh có early stopping trong `base_fold()`
dùng thêm 90% outer train, tương đương khoảng 72% toàn train ở fit đó;
B2/B3 và C0 được refit trên outer train. V5.1 huấn luyện các thành viên
cuối trên toàn bộ train với số vòng khóa trước. TE của train tiếp tục được
cross-fit; TE test dùng đủ nhãn train.

V5.1 không học lại meta bằng dự đoán in-sample từ full models: nó giữ các
OOF V3 trong `changed`, thay phần test bằng dự đoán full refit, rồi gọi cùng
`blend()` và cùng calibration từ V3. Đây là việc chuyển meta học ở chế độ
CV sang full refit; độ phù hợp của phép chuyển này cần được đánh giá riêng.

Số vòng lấy từ median của năm pilot rồi nhân 1,10. Đã đọc lại các số thật:

| Fold pilot | C0 | B6 | C2 | D1 | D2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 2750 | 356 | 767 | 3977 | 1553 |
| 1 | 2173 | 270 | 74 | 3283 | 63 |
| 2 | 2312 | 342 | 191 | 3999 | 31 |
| 3 | 2159 | 958 | 1284 | 3188 | 1154 |
| 4 | 2515 | 242 | 900 | 3036 | 1071 |
| Full sau hệ số 1,10 | 2543 | 376 | 844 | 3611 | 1178 |

Median giúp giảm tác động một pilot cực đoan, nhưng hệ số 1,10 là heuristic
được chốt trước, không phải kết quả của một đường cong học đã xác nhận.
C2 dao động 74–1284 vòng, D2 31–1553 vòng: đây là bằng chứng độ nhạy của
early stopping trong các pilot đã chạy, chưa phải bằng chứng nhân quả cho
chênh public/private.

## Những kết quả có thể và chưa thể kết luận

| Đại lượng | Kết quả | Ý nghĩa |
| --- | ---: | --- |
| OOF V3 đã ghi trong code/lịch sử | 0,95107708 | Baseline V3; lượt phân tích này không tính lại vì thiếu raw frozen bank gốc |
| Public V3 đã ghi | 0,95092 | Bài nộp fold average |
| Public V5.1 đã ghi, khớp ảnh | 0,95123 | Tăng public 0,00031 so với V3 |
| Con số còn lại trong ảnh | 0,94843 | Ảnh thiếu tiêu đề cột; nếu là private thì gap với public là 0,00280 |
| Spearman V3 vs V5.1 trên test | 0,9993963263 | Phần lớn thứ tự giữ nguyên |
| MAE xác suất V3 vs V5.1 | 0,0005759041 | Mức thay đổi trung bình trên test |
| Max thay đổi xác suất V3 vs V5.1 | 0,1207970738 | Một số dòng đổi mạnh dù trung bình nhỏ |
| Spearman Grandmaster A vs V5.1 | 0,9928282187 | V5.1 có thứ tự khác GM nhiều hơn khác V3 |
| Public A và B đã ghi | 0,95154 và 0,95162 | A là GM gốc; B là logit blend GM80/V5.1_20 |

Điểm mạnh có căn cứ: nhiều họ mô hình nhưng cây nông; GLM offset được tạo
ngoài mẫu cho train; smoothing TE; seed averaging; simplex có ràng buộc;
full refit tận dụng thêm dữ liệu so với các fit CV. Khả năng bổ sung cho GM
phù hợp với tương quan test và kết quả public của blend đã ghi, nhưng
tương quan không tự chứng minh tăng AUC hoặc tăng private.

Các giới hạn chính:

- Không có OOF riêng xác nhận chính sách V5.1 full refit tốt hơn V3. Không
  được gọi 0,95107708 là OOF V5.1 hoặc OOF của blend B.
- Mười thành viên dùng chung nhiều feature/TE; B5 trùng ba seed của B6;
  các residual models đều phụ thuộc GLM. Số thành viên không tương đương
  số nguồn lỗi độc lập.
- Feature phụ thuộc nhãn được cross-fit ở base stage, nhưng việc meta
  chia lại bank OOF có sẵn không phải phép kiểm định outer-nested toàn bộ
  quá trình huấn luyện. OOF meta-train có thể được tạo bởi base models đã
  thấy nhãn của meta-validation. Muốn đánh giá toàn kiến trúc nghiêm ngặt
  cần outer validation dựng lại cả base, TE và meta bên trong outer train.
- Meta/standardization/calibration học từ V3 80%-train hoặc các fit có
  early stopping rồi áp sang full refit; không có nhãn test để xác nhận
  ảnh hưởng của thay đổi phân phối score này.
- Digit/exact TE có thể hữu ích ở phân phối hiện tại nhưng độ ổn định với
  giá trị hiếm và phân phối khác cần đo bằng validation phù hợp.
- Chênh public/private của một submission không đủ xác định overfit,
  drift hay một thành viên cụ thể là nguyên nhân. Thiếu nhãn test và
  private V3 cùng bài nộp để kết luận full refit làm private tốt/xấu hơn.

## Kiểm tra thực sự đã chạy

Không chạy notebook tham chiếu, không huấn luyện V5.1, không gọi Kaggle.
Không viết notebook thí nghiệm mới vì yêu cầu lần này là phân tích bản đã có.

Fresh process baseline smoke:

```powershell
$pyV51 = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
& $pyV51 -X utf8 notebooks/run_smoke.py notebooks/00_GM80_V51_20.ipynb --timeout 300
& $pyV51 -X utf8 outputs/v51_model_analysis_20261212/audit_v51.py
```

Notebook00: EXIT0, runner 1,088 giây, 512 ID test thật trong smoke_inputs,
CPU, không fit mô hình. Process độc lập chạy audit: EXIT0, khoảng 1,999 giây
nội bộ, 114 checks PASS. Đọc lại đủ ba smoke CSV; schema/ID duy nhất/tập
đầy đủ/thứ tự mẫu/finite/[0,1] đúng; V5.1 fixture xáo thứ tự thật. Công thức
B độc lập sai số tối đa 1,1102230246251565e-16.

Audit chỉ đọc artifact lịch sử đầy đủ để xác minh output và cấu trúc;
không dùng các dòng test làm dữ liệu huấn luyện hoặc tạo OOF. Ba CSV
V3/V5.1/A có đủ 299.984 ID theo sample_submission; hai SHA của A/V5.1 đúng
pin. Đọc đủ năm seed checkpoint, xác minh thang từng thành viên và số seed,
tính lại median rounds và tương quan đã lưu. Không có fixture tổng hợp mới.
Script audit lần đầu có lỗi cú pháp; đã sửa và chạy lại từ đầu trong process
mới. Chỉ lần EXIT0 được ghi PASS.

Evidence: `outputs/v51_model_analysis_20261212/audit_v51.py` và `audit.json`.
Các nhánh V5.1 training, phép đánh giá OOF mới, ablation và tính AUC test
chưa chạy trong lượt này.
