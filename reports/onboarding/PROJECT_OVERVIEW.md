# Dự án Kaggle S6E11: tài liệu nhập môn và bàn giao

Ngày chốt tài liệu: **11/12/2026**, múi giờ Asia/Bangkok. Người đọc chỉ cần biết lập trình và các khái niệm ML nhập môn. Mục tiêu là hiểu dự án, nhận diện đúng kết quả và có thể trình bày lại mà không phải đọc notebook trước.

Tài liệu được viết từ dữ liệu, mã và hồ sơ có sẵn trong workspace. Điểm leaderboard trong báo cáo là **điểm người dùng cung cấp được lưu trong repo**; lần lập tài liệu này không đăng nhập Kaggle và không lấy điểm mới. Chỗ nào chưa đủ chứng cứ sẽ ghi rõ. Các ví dụ dạy khái niệm được ghi là ví dụ minh họa, không phải kết quả thí nghiệm.

## Mục lục và thứ tự đọc

| Mục bắt buộc | Đọc tại |
|---|---|
| 0. Tóm tắt một trang | [Ngay dưới đây](#s0) |
| 1. Bài toán và cuộc thi | [Trong file này](#s1) |
| 2. Dữ liệu | [Trong file này](#s2) |
| 3. Bản đồ repo | [Trong file này](#s3) |
| 4. Kiến thức nền | [02_models.md](02_models.md#s4) |
| 5. Dòng thời gian tất cả notebook | [03_timeline.md](03_timeline.md#s5) |
| 6. Giải phẫu champion NB37 | [02_models.md](02_models.md#s6) |
| 7. Kết quả và mức độ xác nhận | [Trong file này](#s7) |
| 8. Cách chạy lại | [04_howto_run.md](04_howto_run.md#s8) |
| 9. Điểm mạnh, hạn chế, rủi ro | [Trong file này](#s9) |
| 10. Điểm không nhất quán và dữ liệu còn thiếu | [Trong file này](#s10) |
| 11. Kịch bản thuyết trình và câu hỏi | [05_presentation_guide.md](05_presentation_guide.md#s11) |
| 12. Từ điển A–Z | [06_glossary.md](06_glossary.md#s12) |
| 13. Phụ lục, cây thư mục, nhật ký kiểm chứng | [13_appendix.md](13_appendix.md#s13) |

Trong tài liệu, **NB37** nghĩa là notebook có tiền tố `37_`. **Cell luôn đánh số từ 0 theo JSON**, gồm cả cell Markdown. NB37 nhúng mã nguồn của một notebook khác trong cell 6; dẫn nguồn dạng `cell 6 → ORIGINAL_CELLS[9]` nghĩa là phần nguồn gốc số 9 bên trong cell đó. Quy ước này tránh nhầm số cell đang hiển thị với số cell nguồn nhúng. Bản trích xuất chỉ đọc nằm trong [_audit/nb37_original_cells.txt](_audit/nb37_original_cells.txt).

<a id="s0"></a>
## 0. Tóm tắt một trang

Dự án dự đoán **khả năng một giao dịch là gian lận**, dưới dạng số từ 0 đến 1 trong cột `is_fraud`. Dữ liệu là bảng, không phải ảnh hay văn bản. Metric chính là **ROC-AUC**, thước đo khả năng xếp giao dịch gian lận cao hơn giao dịch hợp lệ. Train có **699.960 giao dịch, 11.689 gian lận, khoảng 1,67%**; test có **299.984 giao dịch** chưa có nhãn trong workspace. (Nguồn: [data/train.csv](../../data/train.csv), [data/test.csv](../../data/test.csv); đã đọc lại trong [_audit/data_profile.json](_audit/data_profile.json).)

**Kết quả private cao nhất có CSV và điểm được người dùng báo trong hồ sơ là NB37, file `submission_c68_50_m50.csv`, ROC-AUC 0,94882.** Private leaderboard là bảng điểm trên phần test ẩn dùng cho đánh giá cuối. File này phối hai hệ dự đoán: **50% C68 + 50% M_rebuilt trên thang logit**. C68 là một ensemble có sẵn; M_rebuilt là pipeline ML/DL được huấn luyện lại từ mã của thành viên nhóm. Ensemble nghĩa là lấy ý kiến của nhiều mô hình để tạo một dự đoán chung. (Nguồn: [reports/40_NB37_FULL_Results_20261208.txt](../40_NB37_FULL_Results_20261208.txt); [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), cell 8.)

**Mốc public được giữ riêng là NB24, ROC-AUC 0,95239.** Public leaderboard dùng phần test công khai điểm trong quá trình thi. Không lấy 0,95239 trừ 0,94882 để kết luận mô hình nào tốt hơn: hai số đo trên hai phần dữ liệu khác nhau. (Nguồn: [reports/64_Best_Version_Reanalysis_20261210.txt](../64_Best_Version_Reanalysis_20261210.txt).)

Cách làm xuyên suốt dự án là khai thác các giá trị số, chữ số thập phân, tương tác và đặc điểm theo nhóm; huấn luyện các mô hình tuyến tính, cây và mạng neural; rồi phối các dự đoán. **OOF**, viết tắt của out-of-fold, là dự đoán cho một dòng train do mô hình không học dòng đó tạo ra. OOF được dùng để đánh giá và học tầng phối. NB37 lưu OOF của riêng M khoảng **0,951774**; chưa có OOF phù hợp để xác nhận toàn bộ blend C68/M. (Nguồn: [run_summary.json](../../outputs/37_mldl_blend/received_20261208/run_summary.json), trường `mldl_cv_meta_auc`; [reports/64…](../64_Best_Version_Reanalysis_20261210.txt).)

Năm điều cần nhớ nhất:

1. **Nhận diện bằng tên file và SHA-256**, dấu vân tay của toàn bộ byte, thay vì chữ “final” hoặc “champion”. CSV 0,94882 có SHA `fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0`. (Nguồn: [best_measured_reference.json](../../outputs/37_mldl_blend/received_20261208/best_measured_reference.json).)
2. **`submission.csv` của NB37 vẫn là C68 gốc**, private 0,94868; muốn dẫn kết quả 0,94882 phải dùng file có tên `submission_c68_50_m50.csv`. (Nguồn: [reports/40…](../40_NB37_FULL_Results_20261208.txt).)
3. **Không nhầm các tỷ lệ 50/50 ở nhiều tầng.** NB37 có tỷ lệ giữa C68/M; riêng M còn có tỷ lệ giữa hai meta-model, tức mô hình phối, và giữa CV/full refit, tức dự đoán từ các fold với dự đoán của mô hình học đủ train. (Nguồn: NB37, cell 6 → ORIGINAL_CELLS[17,19], cell 8.)
4. **Điểm M lịch sử 0,94862 không thuộc M_rebuilt.** CSV lịch sử đã mất; cùng source không bảo đảm cùng dự đoán sau khi train lại. (Nguồn: [reports/38_Champion94868_MLDL62_Blend_Assessment_20261207.txt](../38_Champion94868_MLDL62_Blend_Assessment_20261207.txt).)
5. **Smoke chỉ kiểm kỹ thuật.** Smoke là chạy nhỏ để kiểm đường dẫn, ID, công thức và xuất file; không dùng AUC mẫu nhỏ để chọn mô hình. Các bản sau NB37 chưa tạo được ứng viên đủ bằng chứng thay champion. (Nguồn: [AGENTS.md](../../AGENTS.md); [reports/64…](../64_Best_Version_Reanalysis_20261210.txt).)

<a id="s1"></a>
## 1. Bài toán và cuộc thi

### 1.1 Dự án làm gì?

Các notebook gọi cuộc thi là **Kaggle Playground Series S6E11 — Predicting Credit Card Fraud**, mã input `playground-series-s6e11`. Đây là **phân loại nhị phân**: mỗi giao dịch thuộc lớp hợp lệ hoặc gian lận. Mô hình xuất điểm xác suất liên tục, không xuất quyết định khóa thẻ. (Nguồn: [NB01](../../notebooks/01_GM8_StLGB_CatRel.ipynb), cell 0; [references/S6E11_Grandmaster.ipynb](../../references/S6E11_Grandmaster.ipynb), cell 0; NB37, cell 8.)

Ví dụ minh họa: dự đoán 0,20 thể hiện mô hình đánh giá rủi ro cao hơn một giao dịch có điểm 0,01. Điều đó không tự chứng minh rằng đúng 20% các dòng có điểm 0,20 là gian lận; khả năng xác suất phản ánh tần suất thực gọi là **calibration**, tức hiệu chuẩn xác suất. Cuộc thi ở đây chấm khả năng xếp hạng qua ROC-AUC.

Repo mô tả dữ liệu là bảng **tổng hợp (synthetic)**, tức được tạo bằng một quy trình sinh dữ liệu. ⚠️ **KHÔNG TÌM THẤY TRONG REPO** tài liệu gốc mô tả đầy đủ bộ sinh, định nghĩa nghiệp vụ chính thức của mọi cột, lịch thi hay quy mô leaderboard cuối. Không suy tên “S6E11” thành ngày diễn ra cuộc thi. (Nguồn mô tả synthetic: [reports/eda_master_report_gm80.md](../eda_master_report_gm80.md), Phần I; nguồn cần kiểm tiếp: trang cuộc thi được dẫn trong START_HERE.)

### 1.2 Hiểu ROC-AUC qua ví dụ

ROC biểu diễn quan hệ giữa tỷ lệ bắt đúng gian lận và tỷ lệ báo nhầm giao dịch hợp lệ khi thay ngưỡng. **AUC**, diện tích dưới đường ROC, có thể hiểu là xác suất một dòng gian lận ngẫu nhiên được xếp cao hơn một dòng hợp lệ ngẫu nhiên; trường hợp hòa điểm được tính nửa điểm.

Ví dụ minh họa: có hai dòng gian lận được chấm 0,9 và 0,4, hai dòng hợp lệ được chấm 0,6 và 0,1. Trong bốn cặp gian lận–hợp lệ, mô hình xếp đúng ba cặp, nên AUC = 0,75. Ví dụ này chỉ giải thích metric, không phải một tập con trong dự án. Mã kiểm toán của dự án cũng dùng cách tính từ thứ hạng có xử lý hòa điểm. (Nguồn ứng dụng metric: [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), cell 6 → ORIGINAL_CELLS[4]; [reports/40…](../40_NB37_FULL_Results_20261208.txt).)

Vì gian lận rất hiếm, dự đoán mọi dòng là hợp lệ có thể đạt accuracy cao nhưng không giải quyết bài toán xếp hạng. Accuracy là tỷ lệ phân loại đúng sau khi chọn ngưỡng; AUC đánh giá thứ hạng trước khi chọn ngưỡng. Không có ngưỡng vận hành được xác nhận cho một hệ thống phát hiện gian lận thực tế trong repo.

**Logloss/BCE**, mức phạt xác suất sai, và **AP (average precision)**, tóm tắt chất lượng ưu tiên các dòng dương, là metric phụ được dùng trong nhiều thí nghiệm. Chúng giúp giải thích nhưng không thay thế AUC khi áp dụng điều kiện chọn đã đăng ký. Ví dụ NB20 cải thiện một số metric phụ mà AUC giảm nên bị loại. (Nguồn: [reports/20_Fixed_Rank20_FULL_results_20261130.md](../20_Fixed_Rank20_FULL_results_20261130.md).)

### 1.3 CV, public và private trả lời ba câu hỏi khác nhau

**Cross-validation (CV)** là chia train thành nhiều phần để lần lượt học trên các phần còn lại và kiểm trên phần giữ ra; mỗi phần gọi là **fold**. Điểm CV đo trên train có nhãn được giữ ngoài ở từng lượt. Public và private đo trên các phần của test do bên tổ chức giữ nhãn. Việc chọn thử nghiệm nhiều lần dựa vào một bảng điểm có thể làm mô hình thích nghi với phần dữ liệu đó, gọi là **overfit leaderboard**.

Repo cho một ví dụ cụ thể: NB35 đổi tỷ lệ full-refit/fold-average sang toàn full-refit; public tăng từ mức 0,95158 của C61 gốc lên 0,95167 của ứng viên, nhưng private giảm từ 0,94861 xuống 0,94858. Hai đầu ra khác nhau và điểm đều do người dùng cung cấp; ví dụ này cho thấy vì sao không chỉ chọn bằng public. (Nguồn: [reports/36_NB35_FULL_Decision_20261207.txt](../36_NB35_FULL_Decision_20261207.txt).)

⚠️ **KHÔNG TÌM THẤY TRONG REPO** bằng chứng quy định chính thức tỷ lệ chia public/private. Các phép stress-test 20%/80% trong notebook 15 là **giả định mô phỏng**, không phải bằng chứng cuộc thi chia test đúng tỷ lệ đó. Không gọi kết quả mô phỏng là private score. (Nguồn: [NB15](../../notebooks/15_GM_PostStack_SuperMeta_PrivateSafe_Selector.ipynb), cell 0, 5.)

<a id="s2"></a>
## 2. Dữ liệu

### 2.1 Những file cần phân biệt

| File | Kích thước đọc lại | Nội dung và cách dùng |
|---|---:|---|
| `data/train.csv` | 699.960 dòng × 26 cột | ID, 24 predictor và nhãn `is_fraud` |
| `data/test.csv` | 299.984 dòng × 25 cột | ID và cùng 24 predictor; không có nhãn gian lận |
| `data/sample_submission.csv` | 299.984 dòng × 2 cột | Mẫu `id,is_fraud`; xác định tập ID và thứ tự output |
| `kaggle_inputs/gm_test.csv` | 299.984 dòng × 2 cột | Dự đoán Grandmaster gốc, mốc A; không phải dữ liệu train |
| `kaggle_inputs/v51_refit_test.csv` | 299.984 dòng × 2 cột | Dự đoán V5.1 full refit; dùng cùng A để tính mốc B |
| `smoke_inputs/` | NB00 dùng 512 ID test | Dữ liệu nhỏ để kiểm kỹ thuật; có fixture thật và fixture mô phỏng cho các notebook khác |

Nguồn các kích thước ba file dữ liệu: [CSV gốc](../../data/train.csv) và [_audit/data_profile.json](_audit/data_profile.json); hai prediction đầy đủ: [AGENTS.md](../../AGENTS.md) và [_audit/verification.json](_audit/verification.json); cấu hình smoke: [START_HERE.md](../../START_HERE.md), NB00 cell 1–4. Sample submission cung cấp cấu trúc; giá trị trong cột mẫu không phải nhãn test.

### 2.2 Từ điển các cột đầu vào

Diễn giải dưới đây dựa trên tên cột và cách notebook sử dụng chúng; không gán thêm đơn vị hay quy tắc nghiệp vụ chưa có tài liệu. Cách chia nhóm **13 biến số, 5 phân loại, 6 cờ** lấy trực tiếp từ schema M. (Nguồn: NB37, cell 6 → ORIGINAL_CELLS[4].)

| Nhóm | Cột | Ý nghĩa đọc từ schema/tên cột |
|---|---|---|
| Tiền | `amount_usd`, `account_balance_usd` | Số tiền giao dịch và số dư, tên cột ghi USD |
| Thời gian giao dịch | `hours_since_last_txn`, `txn_count_last_24h`, `time_of_day_hour`, `day_of_week` | Giờ từ giao dịch trước, số lần trong khoảng 24 giờ, giờ trong ngày, mã thứ trong tuần |
| Khoảng cách | `distance_from_home_km` | Khoảng cách tính bằng km theo tên cột |
| Tuổi | `card_age_months`, `customer_age` | Tuổi thẻ theo tháng; tuổi khách hàng |
| Rủi ro và lịch sử | `velocity_score`, `merchant_risk_score`, `cvv_retry_count`, `prior_disputes` | Điểm velocity, điểm rủi ro merchant, số lần thử lại CVV và tranh chấp trước đó |
| Phân loại | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` | Loại merchant, loại thẻ, cách xác thực, kênh và thiết bị |
| Cờ nhị phân | `is_foreign_transaction`, `is_new_merchant`, `used_vpn` | Giao dịch nước ngoài, merchant mới, có dùng VPN |
| Cờ nhị phân | `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` | Lệch quốc gia IP, lệch địa chỉ thanh toán/giao nhận, cờ nghi vấn scam tạo bởi AI |
| Nhận diện | `id` | Khóa để ghép dự đoán, kiểm tập và thứ tự; không phải feature đầu vào M |
| Mục tiêu | `is_fraud` | Hai giá trị 0/1 ở train; số xác suất ở submission |

Tên cờ `is_ai_generated_scam_attempt` **không có nghĩa pipeline dùng LLM**. Mã champion dùng mô hình số học, thống kê, cây và mạng neural cho dữ liệu bảng. ⚠️ **KHÔNG TÌM THẤY TRONG REPO** công thức tạo `velocity_score`, quy ước thứ bắt đầu từ thứ nào, hoặc quy trình gán nhãn các cờ. Nguồn cần kiểm tiếp là data dictionary của input cuộc thi. (Nguồn cách dùng cột: NB37, ORIGINAL_CELLS[4,6,9,11,13,15].)

### 2.3 Phân phối đã đọc trực tiếp

Train có **688.271 hợp lệ và 11.689 gian lận**, tỷ lệ dương **1,66995%**. Toàn bộ cột ở train/test có **0 giá trị thiếu** theo phép đọc pandas của lần audit này. Train và test có ID duy nhất, không giao nhau; test và sample có cùng thứ tự. (Nguồn: [data/train.csv](../../data/train.csv), [data/test.csv](../../data/test.csv), [_audit/data_profile.json](_audit/data_profile.json).)

| Biến số | Nhỏ nhất | Trung vị | Lớn nhất |
|---|---:|---:|---:|
| amount_usd | 1,00 | 27,25 | 6.872,69 |
| hours_since_last_txn | 0,01 | 4,73 | 51,98 |
| txn_count_last_24h | 0 | 3 | 11 |
| distance_from_home_km | 0 | 10,22 | 57,93 |
| card_age_months | 25 | 47 | 73 |
| customer_age | 18 | 52 | 81 |
| account_balance_usd | 58,25 | 1.382,74 | 99.701,39 |
| cvv_retry_count | 0 | 0 | 3 |
| velocity_score | 0 | 18,6 | 72,9 |
| time_of_day_hour | 0 | 12 | 23 |
| day_of_week | 0 | 3 | 6 |
| merchant_risk_score | 0 | 34,2 | 100 |
| prior_disputes | 0 | 0 | 4 |

Nguồn toàn bộ bảng: [data/train.csv](../../data/train.csv), tính lại bằng [_audit/data_and_smoke.py](_audit/data_and_smoke.py), kết quả [_audit/data_profile.json](_audit/data_profile.json). Trung vị là giá trị đứng giữa sau khi sắp xếp. Bảng cho thấy nhiều biến có đuôi phải dài, ví dụ số dư và số tiền; nó không tự chứng minh outlier là dữ liệu sai.

| Biến phân loại | Số mức trong train | Mức phổ biến nhất và số dòng |
|---|---:|---|
| merchant_category | 12 | Online Retail: 155.097 |
| card_type | 5 | Visa: 345.001 |
| auth_method | 5 | 3D Secure: 210.036 |
| channel | 5 | Online: 273.939 |
| device_type | 8 | Android Phone: 237.454 |

Nguồn: cùng `data/train.csv` và `_audit/data_profile.json`. Các phân loại trên có cùng số mức trong test; điều này không chứng minh mọi phân phối đều giống nhau.

Các chi tiết đặc biệt giải thích hướng nghiên cứu:

- Giá trị thập phân/lặp lại được dùng làm khóa: phần nguyên, cents, phần mười, chữ số đầu và chuỗi thập phân gốc. “Cents” với khoảng cách là cách mã hóa phần lẻ, không đổi km thành tiền. M đọc thêm CSV dưới dạng chuỗi để giữ cách viết phần thập phân. (Nguồn: NB37, cell 6 → ORIGINAL_CELLS[4,5].)
- Cờ rủi ro có mức True khá hiếm. Ví dụ `is_ai_generated_scam_attempt=True` có **2.299 dòng**, `used_vpn=True` có **23.665 dòng**. Dự đoán gian lận không thể chỉ dựa vào việc có cờ hay không. (Nguồn: `_audit/data_profile.json`, các `counts_train`.)
- **[Suy luận]** Dấu vết lượng tử hóa và các giá trị lặp lại là lý do hợp lý để thử feature chữ số/tần suất; chúng không chứng minh đã biết bộ sinh dữ liệu. Các notebook 12–14 là lịch sử thử các cách biểu diễn đó, không phải tất cả đều thuộc champion 37. (Nguồn mã: NB12 cell 6; NB13 cell 6; NB37 ORIGINAL_CELLS[5,6].)

<a id="s3"></a>
## 3. Bản đồ repo

| Thư mục/file | Vai trò, ai tạo | Cách dùng khi tiếp quản |
|---|---|---|
| `AGENTS.md` | Chủ dự án đặt mốc A/B và quy tắc nghiên cứu | Đọc trước; giữ mốc riêng và bản gốc nguyên byte |
| `START_HERE.md` | Hướng dẫn khởi đầu của gói workspace | Có thông tin cũ; đối chiếu đường dẫn runner hiện tại |
| `data/` | CSV input cuộc thi trong workspace | Dữ liệu tham chiếu; không sửa nhãn/ID/định dạng số |
| `kaggle_inputs/` | Hai CSV gốc A và V5.1 được đặt tên rõ | Dự đoán test, không dùng làm OOF |
| `references/` | Grandmaster và V5.1 nguyên bản | Đọc mã; không chạy nguyên cấu hình training trên local |
| `version/Submit_V4..V7/` | Notebook và ZIP các phiên bản trước của chủ dự án | Tra nguồn cache V7.2, V7.3 và lịch sử quyết định |
| `GLM/` | Nguồn Champion Layer-2, EDA và gói audit | Nhánh lịch sử có champion public 0,95219; khác C68 |
| `notebooks/` | Notebook thí nghiệm/khôi phục/validation được bàn giao qua từng lượt | Đọc mục lục timeline; không mặc định mọi file là bản production |
| `outputs/` | Script build/audit, smoke, cache và bản kết quả giải nén | Dùng các thư mục `received_...`/`full_results_...` đúng lần chạy |
| `outputs_kaggle/` | ZIP kết quả người dùng đưa về từ Kaggle | Bằng chứng lần FULL; đọc/giải nén bản sao, không thực thi script nhận từ ZIP |
| `reports/` | Log giả thuyết, kết quả, quyết định và bàn giao qua các thời điểm | Đọc báo cáo mới và đối chiếu artifact; tài liệu cũ có thể chưa cập nhật |
| `smoke_inputs/` | Mẫu thật và các fixture kỹ thuật đã chuẩn bị | Xem manifest để biết nhánh thật/mô phỏng; không dùng điểm để chọn winner |
| `runs/` | Vị trí nhận kết quả được quy tắc cũ đề xuất | **Không có ở root hiện tại**; kết quả thực ở outputs_kaggle/ và outputs/ |
| `S6E11_Final_Results_95.237.zip` | Gói nghiên cứu AtomicV2/TripleSmooth lịch sử | Khác C68/M và không phải NB37 champion |
| `FJCAI2027-Template.zip` | Template hội nghị cho báo cáo khác | Chỉ là template, không là nguồn kết quả mô hình |
| `reports/onboarding/` | Bộ tài liệu mới của lượt này | Điểm vào là file đang đọc; `_audit/` giữ bằng chứng tạo tài liệu |

Nguồn: [AGENTS.md](../../AGENTS.md), [START_HERE.md](../../START_HERE.md), [reports/18…](../18_Final95237_ZIP_Audit_20261130.md), [reports/64…](../64_Best_Version_Reanalysis_20261210.txt), kiểm kê trực tiếp trong [_audit/tree_before.txt](_audit/tree_before.txt). Cây hai–ba cấp và tên tất cả notebook có ở [phụ lục](13_appendix.md).

Trong `notebooks/` có **44 file .ipynb**, gồm **hai bản số 30**, không có file mang số 33 hoặc 34. Hai reference được kiểm kê riêng, tổng cộng **46 notebook** trong hai thư mục này. Số báo cáo không nhất thiết trùng số notebook: ví dụ báo cáo 40 nói về kết quả NB37. (Nguồn: [_audit/notebooks_inventory.json](_audit/notebooks_inventory.json).)

<a id="s7"></a>
## 7. Kết quả: đọc đúng loại bằng chứng

### 7.1 Các mốc leaderboard đã lưu

“Chưa có” dưới đây nghĩa là **⚠️ KHÔNG TÌM THẤY TRONG REPO điểm tương ứng**, không phải bằng 0. Không lấy kết quả ở một phần test thay cho phần còn lại.

| Mô hình/output | Public ROC-AUC được báo | Private ROC-AUC được báo | Nguồn và trạng thái |
|---|---:|---:|---|
| A: Grandmaster gốc | 0,95154 | Chưa có | AGENTS xác định file; reports/64 tổng hợp điểm |
| B: logit GM80/V5.1-refit20 | 0,95162 | Chưa có | reports/64; công thức cố định trong AGENTS |
| NB11-D | 0,95195 | Chưa có | reports/README_Best_PublicLB_095195.md, mốc lịch sử |
| NB13-03b | 0,95200 | Chưa có | reports/experiment_log.md, mục kết quả FULL NB13 |
| Champion Layer-2 trong GLM | 0,95219 | Chưa có | reports/17_Champion_CQ12_FULL_results_20261130.md |
| Experimental AtomicV2 TripleSmooth | 0,95237 | Chưa có | reports/18_Final95237_ZIP_Audit_20261130.md |
| **NB24 LocalTargetRisk** | **0,95239** | Chưa có | reports/24_Results_and_25_ContextRisk_Handoff.md; mốc public giữ riêng |
| C61 Ultimate gốc | 0,95158 | 0,94861 | reports/64; champion thuộc giai đoạn khác |
| NB35 toàn full refit | 0,95167 | 0,94858 | reports/36_NB35_FULL_Decision_20261207.txt; không thay C61 |
| C68 đầu vào NB37 | 0,95163 | 0,94868 | reports/38_Champion94868_MLDL62_Blend_Assessment_20261207.txt |
| ML/DL lịch sử của thành viên | 0,95157 | 0,94862 | reports/38; CSV cũ đã mất |
| M_rebuilt của NB37 | Chưa có | Chưa có | reports/40; đã có CSV nhưng chưa có điểm riêng |
| NB37 C68/M 75/25 | Chưa có | 0,94880 | reports/40; đúng file `submission_c68_75_m25.csv` |
| **NB37 C68/M 50/50** | Chưa có | **0,94882** | reports/40; đúng file `submission_c68_50_m50.csv` |

Nguồn tổng hợp đối chiếu: [reports/64_Best_Version_Reanalysis_20261210.txt](../64_Best_Version_Reanalysis_20261210.txt); các báo cáo gốc dẫn theo tên trong bảng. NB25/NB27 cũng được báo public 0,95239, nhưng chưa qua điều kiện chọn để thay NB24. Điểm NB28 0,95239 được báo theo ngữ cảnh, chưa xác nhận rõ tên file. (Nguồn: [reports/28…](../28_FULL_results_and_branch_stop_20261201.md).)

Ở đây “kết quả chính” là **điểm được chủ dự án báo cho đúng CSV đã nhận**, không phải chứng nhận xếp hạng cuối cuộc thi. ⚠️ **KHÔNG TÌM THẤY TRONG REPO** bảng tổng kết Kaggle độc lập với đủ tên bài nộp/SHA/public/private cho mọi mốc. Chưa đủ dữ liệu để nói NB37 vượt A, B hoặc NB24 trên cùng private.

### 7.2 OOF của riêng M và ablation

| Thành phần | OOF AUC được artifact ghi |
|---|---:|
| F01e: GLM tạo offset | 0,951297 |
| F02e: residual XGBoost | 0,951340 |
| F03a: standalone XGBoost | 0,951131 |
| F04c: RealMLP | 0,950597 |
| F03b: EBM | 0,949451 |
| Meta residual decomposition | 0,951767 |
| Meta rank-logit | 0,951769 |
| Hai meta phối 50/50 | **0,9517736692000698** khi tính từ vector OOF |

Nguồn từng pillar và hai meta: [mldl_training_metrics.json](../../outputs/37_mldl_blend/received_20261208/mldl_training_metrics.json); giá trị đủ chữ số của blend: [run_summary.json](../../outputs/37_mldl_blend/received_20261208/run_summary.json) và kiểm lại trong [_audit/verification.json](_audit/verification.json). Cách tạo prediction được giải thích ở [mục 6](02_models.md#s6).

**Ablation** là bỏ một bộ phận để đo thay đổi của toàn hệ. M có **LOFO (leave-one-family-out)**, lần lượt bỏ một họ mô hình: AUC giảm được ghi khoảng **195 ppm khi bỏ F02e, 126 ppm khi bỏ F03a, 47 ppm khi bỏ RealMLP, 23 ppm khi bỏ EBM**; ppm là một phần triệu AUC, bằng 0,000001. Đây là chẩn đoán của tầng meta hiện có, chưa phải đóng góp private của từng họ. Phép bỏ F02e còn thay anchor sang thành phần đầu tiên còn lại theo mã, vì vậy không nên đọc thành một tác động nhân quả thuần của riêng F02e. (Nguồn: cùng metrics JSON, trường `lofo`; NB37 cell 6 → ORIGINAL_CELLS[17].)

Mean AUC qua các fold của M là **0,9517859782**, còn AUC gộp OOF là **0,9517736692**. Mean fold là lấy trung bình các AUC riêng; pooled là ghép toàn bộ OOF rồi tính một lần. Chúng không bắt buộc bằng nhau. Logloss gộp là **0,0438000824**. Có đủ vector để tính lại các số này; bảng từng fold có trong [phụ lục](13_appendix.md#folds). (Nguồn: `mldl_oof_with_ids.csv`, [reports/40…](../40_NB37_FULL_Results_20261208.txt), `_audit/verification.json`.)

### 7.3 Mức tăng private và độ ổn định

Blend 50/50 tăng **0,00014** so với C68 và **0,00002** so với 75/25 theo các điểm đã báo. Không có private labels để lập khoảng tin cậy cho các chênh này. Chỉ có các tỷ lệ đã thử, chưa chứng minh 50/50 là tỷ lệ tối ưu. (Nguồn: [reports/40…](../40_NB37_FULL_Results_20261208.txt).)

Trên test không nhãn, C68/M có Spearman khoảng **0,993594**; ở top 2% gồm **6.000 ID**, chúng khác **337 ID mỗi phía**. Spearman đo độ giống thứ hạng; top overlap đo số phần tử được cả hai cùng xếp vào đầu danh sách. Các số này cho thấy hai dự đoán khác nhau, không đo được chúng sai độc lập hay blend tăng AUC. (Nguồn: reports/40, mục “Mức khác biệt trên test”.)

Các notebook sau NB37 có thử học trọng số, hiệu chỉnh offset, tăng ensemble RealMLP, đổi kiểu digit của EBM và thêm cờ `is_clean`; chưa phép thử nào đủ điều kiện thay champion. NB44 đang kiểm định toàn recipe trên cùng outer-held, tức tập train được giữ ngoài cả hai pipeline; kết quả nhận hiện tại vẫn partial. (Nguồn: reports/47, 53, 58, 63 và [reports/68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt](../68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt).)

<a id="s9"></a>
## 9. Điểm mạnh, hạn chế và rủi ro

### Điểm mạnh có thể dẫn chứng

- **Nhận diện output rõ:** kiểm SHA, ID, thứ tự, hai cột và phạm vi xác suất. Hai công thức blend có thể kiểm lại trực tiếp từ endpoint CSV, không cần train. (Nguồn: NB37 cell 8; `_audit/verification.json`.)
- **Giữ đối chứng cùng lần chạy trong nhiều thí nghiệm:** ví dụ NB42/NB43 tái lập control từ NB37 chính xác sau cast float32 rồi mới so thay đổi. Float32 là kiểu lưu số ít chính xác hơn float64, nên phải nói rõ chính sách so sánh. (Nguồn: reports/58, 63.)
- **Dùng lại tính toán:** cache lưu prediction trung gian, checkpoint là mốc trạng thái để tiếp tục sau ngắt; manifest liệt kê file và hash. NB37 ghi đủ source/data/environment để từ chối cache khác bối cảnh. (Nguồn: NB37 cell 8, `RunState`.)
- **Bàn giao NB37 tự chứa source M:** mã mô hình nằm trong notebook; cần input dữ liệu và C68, không cần file source trong Downloads hoặc Drive lúc chạy FULL. (Nguồn: NB37 cell 0, 6, 8.)
- **Có quyết định dừng:** NB39, 40–43 không được nâng cấp chỉ vì một metric nhỏ cải thiện. Gate là tập điều kiện chọn đã đặt trước, được giữ sau khi thấy kết quả. (Nguồn: reports/47, 53, 58, 63.)

### Hạn chế có ảnh hưởng đến diễn giải

**Validation của toàn champion chưa hoàn tất.** Global base OOF là ma trận OOF được sinh một lần cho các base model rồi tái dùng để học/kiểm tầng meta. Khi giữ ra một fold cho meta, base prediction của các dòng dùng để học meta có thể được tạo bởi mô hình đã học nhãn fold đó. Vì vậy chỉ tách nhãn ở lần fit meta cuối chưa làm toàn hệ độc lập. NB37 có OOF hữu ích cho chẩn đoán M, nhưng chưa là bằng chứng fully nested, tức tách biệt ở mọi tầng, cho blend cuối. (Nguồn: NB37 ORIGINAL_CELLS[17]; reports/64.)

**Một số vòng bên trong vẫn có phụ thuộc nhãn cần lưu ý.** M tạo target encoding, tức thống kê rủi ro theo nhóm từ nhãn, trên outer-fit trước khi tách phần early stopping. Early stopping chọn số vòng bằng một tập nhỏ giữ ra, nhưng các feature training có thể đã chịu ảnh hưởng nhãn phần giữ ra đó. C68 có vấn đề tương tự giữa atomic statistics và inner GLM offset; training/query margin còn khác cách calibration. Hồ sơ không chứng minh dùng trực tiếp nhãn outer-held để fit base model; không đồng nhất rủi ro đánh giá nội bộ với sử dụng nhãn test. (Nguồn: reports/64; NB37 ORIGINAL_CELLS[9,11]; C68 cell 12, 18, 20, 22.)

**Không thể quy gain cho riêng deep learning.** C68 và M khác nhiều mô hình, feature, fold và meta. C68 có TabM đã train nhưng hệ số production chỉ được in **0,00000** sau làm tròn; LOFO RealMLP trong M không phải ablation private toàn champion. (Nguồn: reports/38; metrics M `lofo`.)

**Tái lập chưa đồng nghĩa nguyên byte.** Code, seed và hash giúp biết chạy đúng recipe, nhưng package/GPU, tính không tất định và lưu float32 có thể thay output khi train lại. Lần FULL M đã nhận mất khoảng **3 giờ 49 phút 45 giây**, chưa gồm tạo C68. Đó là số đo một lần, không phải cam kết tài nguyên mới. (Nguồn: run_summary NB37, `elapsed_seconds=13784.854`; reports/40.)

**Dùng lại nhãn và leaderboard nhiều lần.** Một feature không dùng nhãn vẫn có thể được chọn vì người nghiên cứu đã xem điểm nhiều lần. Các khoảng DeLong, phép ước lượng bất định từ cặp prediction cố định, không bao gồm toàn bộ quá trình thử/chọn/refit. Không gọi feature “miễn nhiễm overfit private” chỉ vì bản thân nó không dùng y. (Nguồn ví dụ ngôn ngữ quá mạnh: NB13 cell 0; giới hạn: reports/17 FULL, reports/64.)

**Nợ tài liệu và phụ thuộc trung gian:** có nhiều chữ “champion”, hai notebook số 30, đường dẫn Temp đã mất và các ZIP chỉ có prediction production. Muốn tái tạo lịch sử cần đúng artifact, không chỉ Run All mọi notebook theo số. (Nguồn: START_HERE; reports/experiment_log; reports/18; cây file.)

<a id="s10"></a>
## 10. Điểm không nhất quán và dữ liệu còn thiếu

| Vấn đề | Đối chiếu và cách đọc đúng | Điều cần bổ sung/ai có thể xác nhận |
|---|---|---|
| “Champion68” so với “95.237” | C68 đặt theo private 0,94868; ZIP 95.237 thuộc nhánh Experimental public 0,95237. Hai hệ khác nhau | Chủ dự án giữ bảng tên/SHA/điểm chung; nguồn: reports/18, 38, 40 |
| “Tốt nhất” public so với private | NB24 giữ mốc public 0,95239; NB37 50/50 giữ mốc private 0,94882 có CSV đã nhận | Điểm public/private của cùng các mốc nếu muốn so trực tiếp; nguồn: reports/64 |
| Default khác file đạt private cao nhất | NB37 `submission.csv` = C68, SHA 8dc970…; 0,94882 là file 50/50, SHA fe2919… | Đã giải quyết bằng hash và readback; không cần đổi output gốc |
| `run_summary.blend_private=null` nhưng báo cáo ghi điểm | Notebook xuất summary trước khi người dùng báo điểm; summary không tự cập nhật sau nộp | Dẫn `best_measured_reference.json` và reports/40 cho điểm, summary cho training |
| Notebook ghi “private unknown” | Đây là mô tả lúc bàn giao trước kết quả; sau đó reports/40 cập nhật hai blend | M_rebuilt riêng vẫn chưa có điểm; không gán điểm cũ |
| README “best 0,95195” đã cũ | Đúng với NB11 ở thời điểm viết; sau có NB13/NB24 và nhánh private | Đọc reports/64 và hồ sơ thời gian; không sửa README trong lượt này |
| `OOF GM80 ≈0,951460` được gọi là B trong EDA cũ | Không đủ lineage để xem đó là OOF của đúng B full-refit cố định trong AGENTS | Cần OOF V5.1 phù hợp và cùng fold/seed; giữ số EDA ngoài bảng xác nhận B |
| `nested` trong tên hàm | C68/M tái dùng global base OOF; chỉ nested một phần không bảo đảm cả pipeline | Hoàn tất paired outer validation phù hợp; nguồn: reports/64, NB44 |
| C68 reports cũ nói C61/bốn pillar | `FINAL_MODEL_DECISION.md`/`VALIDATION_AUDIT.md` trong gói C68 chưa cập nhật; notebook/summary/ledger EXP041 cùng xác định C68 tám pillar | Dùng source + saved output + SHA đúng, không dùng report cũ để nhận diện; reports/38 |
| Nguồn M lịch sử trong Downloads | Notebook nguồn có SHA đã pin và mã được nhúng trong NB37; CSV M lịch sử không còn | Nếu cần so chính xác bản lịch sử: chủ file phải cung cấp CSV/checkpoint cũ; reports/38 |
| ZIP 95.237 ghi chưa submit | Trạng thái đóng gói trước; reports/18 bổ sung xác nhận người dùng về Experimental cuối | Không gán public đó cho Primary; thiếu nhãn/OOF từng hàng gói gốc |
| Notebook 30 có hai bản; không có 33/34 | Bản `_Resume` sửa vận hành; báo cáo 33/34 là kết quả NB32 | Không suy ra thiếu hai notebook cần chạy; xem timeline |
| `run_smoke.py` ở root trong START_HERE | Runner thực tế ở `notebooks/run_smoke.py`; `runs/` root hiện vắng | Dùng lệnh có `notebooks/` như reports/64; nguồn: kiểm kê trực tiếp |
| Notebook 15 hứa dưới một phút | Log FULL ghi **683,34 giây**; mục tiêu/ước lượng và thời gian đo khác nhau | Dẫn số đo, không hứa runtime từ giới thiệu; experiment_log mục 22 |
| Hai trường runtime của NB37 hơi khác | Source metrics ghi **13.778,4 giây**, wrapper summary ghi **13.784,854 giây**; hai bộ đếm bao phủ phạm vi khác nhau | Dùng wrapper elapsed khi mô tả lần NB37 đầy đủ; nguồn: mldl_training_metrics.json và run_summary.json |
| Notebook 14 hiện tại khác bản có kết quả | Log FULL ghi **v4**, file hiện tại đã có sửa về sau | Không gọi kết quả cũ là FULL đã chạy của mọi revision hiện tại; experiment_log mục 19 |
| NB28 public 0,95239 | Tên candidate được suy từ ngữ cảnh; default cũng là NB24 có cùng điểm | Chủ dự án xác nhận tên/SHA nếu cần đưa NB28 vào bảng bài nộp chính thức; reports/28 |
| NB29/NB36 chưa có kết quả FULL trong hồ sơ đã rà | Có notebook, hướng dẫn và smoke; không tìm được gói FULL tương ứng để kết luận | Người chạy bổ sung output; không coi “đã viết” là “đã thắng” |
| NB44 mới partial | C68 outer 0 xong nhưng M chưa đủ query cuối; chưa có paired blend metric | Cần artifact hoàn tất đúng outer scope; không điền OOF thiếu bằng endpoint/global OOF; reports/68 |
| Kết quả Stacking Recovery ngoài nhánh | Tự báo public 0,95309/private 0,94985 nhưng thiếu final CSV/bundle/OOF xác minh; có dùng private feedback | Tác giả cung cấp artifact/lineage trước khi xếp cạnh champion; reports/64, experiment_log mục External |
| Tỷ lệ public/private và thời hạn cuộc thi | ⚠️ KHÔNG TÌM THẤY TRONG REPO bằng chứng chính thức | Kiểm trang cuộc thi, không lấy mô phỏng 20/80 làm quy định |
| Đóng góp riêng DL vào private | Chưa có ablation toàn champion cùng điều kiện và điểm private | Cần protocol riêng; không suy từ tên notebook hay weight làm tròn |

Danh sách trên là các giới hạn đã tìm thấy trong nguồn đọc, không phải yêu cầu người tiếp quản phải chạy thêm thí nghiệm. Các khoảng trống về điểm và CSV lịch sử có thể do chủ dự án hoặc tác giả nguồn bổ sung. Các khoảng trống validation cần đúng prediction có lineage; không thể vá bằng việc đặt tên lại CSV test.

Đọc tiếp [giải phẫu champion](02_models.md#s6), [cách chạy](04_howto_run.md#s8) hoặc [kịch bản thuyết trình](05_presentation_guide.md#s11).

## Nhật ký kiểm chứng

Đã chạy lại smoke NB00 và smoke kỹ thuật NB37 trên bản sao cô lập, đọc lại CSV và tính lại OOF M từ artifact. Verifier có **94 kiểm tra PASS**, gồm hash/ID/công thức/metric và **18 khẳng định được chọn ngẫu nhiên để đối chiếu nguồn**; không fit mô hình hoặc optimizer. Nguồn: [_audit/verification.json](_audit/verification.json), hai receipt smoke trong `_audit/`.

Chi tiết từng khẳng định, lệnh/thời gian, phần thật/mô phỏng, giới hạn chưa chạy và thay đổi song song ngoài phạm vi nằm cuối [13_appendix.md](13_appendix.md#verification). Các số leaderboard chỉ được đối chiếu với hồ sơ người dùng đã báo; không có nhãn test để tự tính lại.
