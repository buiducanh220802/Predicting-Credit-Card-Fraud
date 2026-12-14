# Bộ thuyết trình: từ Frozen V1 đến V5.1 full refit

Mục lục: [Chuẩn bị](#prep) · [Dàn ý slide](#slides) · [Kịch bản 10 phút](#ten) ·
[Kịch bản 5 phút](#five) · [Hỏi đáp](#qa) · [Không nên khẳng định](#dont) · [Ôn nhanh](#review).

Đọc [tổng quan](01_overview.md), [pipeline từng bản](04_version_by_version.md) và
[các khoảng trống](08_inconsistencies_and_gaps.md) trước khi dùng. Nội dung dưới đây là
dàn ý và lời nói có thể chỉnh sửa, chưa phải một tệp PowerPoint đã dựng.

<a id="prep"></a>
## Chuẩn bị và cách dẫn nguồn

**[Kiến thức nền]** Một bài trình bày tốt cần trả lời được: đang dự đoán gì, kiểm tra bằng
cách nào, thay đổi gì, kết quả nào thực sự đo được. Không cần đọc hết cấu hình trên slide;
đưa chúng vào phần phụ lục để trả lời khi được hỏi.

**[Sự thật từ repo]** Ba nguồn viết tắt dùng xuyên suốt trang:

| Ký hiệu | Nguồn chính xác |
|---|---|
| V1-src | `outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb` |
| V3-src | `outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb` |
| V51-src | `references/V5_01_Full_Refit.ipynb` |
| Summary | `outputs/v3_to_v51_lineage_20261213/sources/V3_final_ensemble_summary_original.json` |
| Lineage | `outputs/v3_to_v51_lineage_20261213/lineage_audit.json` |
| Public | README V1/V3 trong cùng thư mục `sources/`, §2; `version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb`, cell0 cho V5.1 |

Cell được đánh số từ **0**, tính cả cell Markdown; đây là quy ước trích nguồn của bộ tài liệu.
Thời lượng bên dưới là **[Suy luận]** về cách phân bổ lời nói, chưa được đo bằng một buổi tập.
Nhãn nguồn vẫn cần giữ trong bản slide cuối, kể cả khi rút gọn lời trên màn hình.

<a id="slides"></a>
## Dàn ý 15 slide

| Slide, thời gian dự kiến | Tiêu đề và ý chính | Hình hoặc bảng | Ghi chú lời nói, nguồn |
|---|---|---|---|
| 1 · 25 giây | Câu hỏi nghiên cứu: xếp hạng giao dịch có nguy cơ gian lận | Sơ đồ giao dịch → điểm rủi ro | Giải thích nhãn `is_fraud`; chưa nói chọn ngưỡng khóa thẻ. [Sự thật từ repo] `data/train.csv`, schema trong [02](02_data.md) |
| 2 · 35 giây | Dữ liệu mất cân bằng | Train/test, số nhãn dương/âm | Train **699.960**, dương **11.689**; test **299.984**. Không dùng accuracy làm thành tích. [Sự thật từ repo] `_evidence/full/facts.json`, data_profiles, đọc từ `data/*.csv` |
| 3 · 35 giây | ROC-AUC đo thứ tự, chưa đo chất lượng xác suất | Ví dụ cặp dương/âm của [01](01_overview.md) | [Kiến thức nền] Giải thích xác suất một hàng dương được xếp trên một hàng âm; public/private là hai tập nhãn ẩn khác nhau |
| 4 · 45 giây | Luồng có bằng chứng: V1 → V3 → V5.1 | Mermaid của [01](01_overview.md) | [Sự thật từ repo] V3 được đóng gói thành release V2; NB37 là nhánh hệ khác. Nguồn: Lineage và `reports/V1_V3_V51_Canonical_Flow_20261213.md`, §§1–4 |
| 5 · 40 giây | V1: mô hình đơn giản và phối thứ hạng | GLM + LightGBM + XGBoost → rank blend | [Sự thật từ repo] Trọng số **0,45/0,20/0,35** theo thứ tự vừa nêu; V1-src cell20. GLM là hồi quy logistic có đặc trưng biến đổi |
| 6 · 45 giây | Tạo đặc trưng đúng phạm vi fit | Train fold → encoder → validation | [Sự thật từ repo] V1 tree **60** cột, V3 tree **69**; TE học từ nhãn phải nằm trong fold. Nguồn: V1-src cells6,8,14; V3-src cells6,11. Nêu ngoại lệ spline V1 fit toàn X |
| 7 · 40 giây | V3: mở rộng bank, GLM cung cấp nền | GLM → offset → residual trees | [Sự thật từ repo] **10** thành viên A3/A4/B2/B3/B5/B6/C0/C2/D1/D2; V3-src cells9–15, Summary.members. Offset là điểm nền cộng vào log-odds |
| 8 · 45 giây | OOF và học cách phối | Base OOF → standardized logits → simplex meta | [Sự thật từ repo] Outer **5-fold**, seed **42**; trọng số không âm tổng bằng một; V3-src cells2,17. Giải thích giới hạn fixed OOF bank khi nói về nesting |
| 9 · 45 giây | Những thành viên giống và khác nhau | `02_v3_weights.png`, `03_v3_oof_correlation.png` | [Sự thật từ repo] Trọng số là kết quả phối, chưa phải đóng góp nhân quả; GLM còn có vai trò gián tiếp qua offset. Nguồn: manifest V3, V3-src cells9,17 |
| 10 · 45 giây | V1 → V3 đã đo được gì? | `04_v1_v3_folds.png` | [Sự thật từ repo] OOF **0,95089886→0,95107708**, public **0,95069→0,95092**; Summary và Public. Nói đây là kết quả legacy, không chứng nhận toàn bộ quy trình không thiên lệch |
| 11 · 40 giây | V5.1 thay cách train cho test | OOF V3 giữ lại; full-train model tạo test mới | [Sự thật từ repo] V51-src cells5,10–12. Không có hàng OOF mới cho full policy; giải thích vì sao train trên tất cả dữ liệu không tự tạo điểm validation |
| 12 · 45 giây | Fixed rounds và calibration | Bảng median pilot × multiplier; đường sigmoid | [Sự thật từ repo] Multiplier **1,10**, C2 **844** rounds; V51-src cells11–12 và `V5.1.zip::s6e11_v5/full/refit/refit.json`. Platt hệ số dương bảo toàn thứ hạng; V51-src cell5 |
| 13 · 40 giây | Kết quả cuối và giới hạn kết luận | `01_cv_public.png` | [Sự thật từ repo] Public V5.1 **0,95123**; Public. Ô CV V5.1 để trống có chủ đích. Ảnh có **0,94843** thiếu header nên chưa gán private |
| 14 · 40 giây | Điều gì đã thử mà chưa thành công? | V4 ablation và V6 stability gate từ [05](05_limitations_and_future.md) | [Sự thật từ repo] V4.1 bỏ lead2 làm ensemble **0,95106075**; V4.1_screen.json. V6 EBM+Digit tăng pooled nhưng chỉ **3/5** fold thắng; screening.csv |
| 15 · 35 giây | Điều đã học và hướng kiểm chứng tiếp | Ba kết luận + một bước thực nghiệm | [Suy luận] Ưu tiên validation end-to-end cho full policy và export artifact rõ ID/fold; chưa hứa thêm gain. [Sự thật từ repo] Các lỗ hổng được chỉ ra trong [08](08_inconsistencies_and_gaps.md) |

Các PNG ở [figures/](figures/); cách tính và nguồn từng số nằm trong
[script](figures/make_figures.py). Bản gốc của biểu đồ dùng trục phóng to có ghi rõ miền;
giữ dòng cảnh báo nếu cắt hình đưa vào slide.

<a id="ten"></a>
## Kịch bản nói khoảng 10 phút

Phần này viết thành lời có thể đọc. Dấu nhãn và ngoặc nguồn là ghi chú biên tập, không cần
đọc thành tiếng. Tốc độ nói và khoảng dừng quyết định thời lượng thực tế.

**Mở bài, slide 1–3.** “Dự án của em dự đoán mức rủi ro gian lận của từng giao dịch. Đầu ra
là một điểm từ thấp đến cao, dùng để sắp xếp giao dịch cần xem trước. Trong dữ liệu train,
có 699.960 giao dịch nhưng chỉ 11.689 hàng mang nhãn gian lận. Vì vậy, một cách đánh giá
chỉ đếm số lần đoán đúng có thể gây hiểu lầm: mô hình luôn đoán không gian lận vẫn có vẻ
đúng ở rất nhiều hàng.” [Sự thật từ repo: `data/train.csv`; số đếm được đọc lại trong
`_evidence/full/facts.json`, data_profiles.train.csv.]

“Metric ở đây là ROC-AUC, tức khả năng đặt một giao dịch gian lận cao hơn một giao dịch
bình thường. Ví dụ minh họa: hai hàng gian lận có điểm 0,8 và 0,3, hai hàng bình thường có
điểm 0,4 và 0,1. Có bốn cặp dương–âm, ba cặp đúng thứ tự, nên AUC bằng 0,75. Ví dụ này
cho thấy AUC nhìn thứ tự chứ không yêu cầu điểm 0,8 phải tương ứng đúng 80% gian lận.”
[Kiến thức nền; ví dụ tự đặt, không phải kết quả dự án.]

“Kaggle còn chia phần chấm công khai và phần chấm kín. Một thay đổi tốt trên public chưa
đủ đảm bảo nó tốt trên private. Trong bài này em sẽ phân biệt rõ số đo bằng nhãn train,
điểm Kaggle được ghi lại, và những chỗ hiện chưa đủ bằng chứng.” [Kiến thức nền.]

**Luồng và V1, slide 4–6.** “Có nhiều số phiên bản trong thư mục, nhưng trục của câu chuyện
là Frozen V1, research V3 và V5.1 full refit. Research V3 từng được đóng gói dưới tên release
V2. Việc xác định này dựa trên notebook, manifest và đối chiếu file dự đoán, không dựa vào
tên V2 hay V3 đứng riêng. NB37 thuộc một hệ mô hình khác nên em dùng nó làm nhánh đối
chiếu, không thêm vào giữa ba bản này.” [Sự thật từ repo: Lineage; canonical flow §§1–4.]

“V1 phối ba họ: hồi quy logistic với đặc trưng biến đổi, LightGBM và XGBoost. Hồi quy logistic
cho điểm nền có tính cộng; cây học những luật phân nhánh mà phần cộng chưa diễn đạt tốt.
V1 chuyển từng score thành thứ hạng rồi phối, với GLM 45%, XGBoost 35%, LightGBM 20%.
Cách này giảm sự phụ thuộc vào thang điểm khác nhau của mỗi mô hình, nhưng thứ hạng
đầu ra không tự là một xác suất đã được hiệu chỉnh.” [Sự thật từ repo: V1-src cell20;
Kiến thức nền: vai trò tuyến tính, cây và rank.]

“Một phần quan trọng là target encoding: thay một nhóm bằng mức rủi ro học từ nhãn của
nhóm ấy, có làm trơn để nhóm hiếm không quá cực đoan. Khi dùng nhãn để tạo đặc trưng,
không được để nhãn validation tham gia fit encoder của chính validation. Code có các tầng
fold cho việc này. Tuy vậy, em không khẳng định toàn pipeline tuyệt đối không rò rỉ: spline
của V1 được fit trên toàn train và test trước outer fold. Nó không trực tiếp dùng nhãn,
nhưng khác với cách chỉ fit trong train fold.” [Sự thật từ repo: V1-src cells6,8,12;
Kiến thức nền: supervised encoding và transductive preprocessing.]

**V3, slide 7–10.** “V3 giữ tư tưởng mô hình đơn giản nhưng tăng bank lên mười thành viên.
Điểm đáng chú ý là GLM không chỉ đứng trong blend. Dự đoán GLM còn làm offset: điểm nền
trên thang log-odds để một số cây học phần cần sửa. Ví dụ, thay vì yêu cầu cây học lại
toàn bộ xu hướng số tiền và mức rủi ro, cây có thể tập trung vào trường hợp mà nền GLM
chưa đủ.” [Sự thật từ repo: Summary.members; V3-src cells9,11,13,15; Suy luận: ví dụ
về thông tin mà cây có thể bổ sung, chưa phải phân tích nhân quả đã đo.]

“Để học cách phối, mỗi mô hình tạo OOF: từng hàng train được chấm bởi mô hình base chưa
train trên hàng đó. Các cột score sau đó chuyển sang logit, chuẩn hóa và đưa vào tầng meta,
tức mô hình học từ dự đoán của mô hình khác. V3 ràng buộc trọng số không âm và tổng bằng
một. Nó tối ưu loss logistic có điều chuẩn, không trực tiếp tối ưu ROC-AUC. Tầng meta có
cross-fitting, nhưng dùng một bank OOF cố định; vì thế không nên gọi đây là nested toàn
pipeline hoàn toàn độc lập.” [Sự thật từ repo: V3-src cells7,17; Kiến thức nền: OOF/meta.]

“Biểu đồ trọng số cho thấy một thành viên đơn lẻ thấp điểm vẫn có thể nhận trọng số đáng
kể. Biểu đồ tương quan cho thấy các thành viên rất giống nhau, đặc biệt các biến thể dùng
chung nền hoặc seed. Em không đọc trọng số thành phần như phần trăm đóng góp vào AUC.
Muốn đo đóng góp, cần bỏ hoặc thay thành phần rồi đánh giá lại đúng protocol.”
[Sự thật từ repo: manifest và OOF gốc research_v3; Kiến thức nền: ablation.]

“Trong kết quả lưu, V1 đạt OOF 0,95089886 và V3 đạt 0,95107708. Public tương ứng tăng từ
0,95069 lên 0,95092. Các fold ghi lại đều tăng, nhưng mức tăng rất khác nhau. Có bootstrap
trên prediction đã fit; em coi nó là bằng chứng trong phạm vi prediction đó, chưa phải bảo
đảm mọi lựa chọn nghiên cứu sẽ lặp lại có cùng mức gain.” [Sự thật từ repo: Summary,
final_oof_auc/v1_ens_oof_auc/win_folds/v1_folds/bootstrap_1000; Public.]

**V5.1, slide 11–13.** “V5.1 chủ yếu thay cách tạo dự đoán test. Thay vì chỉ trung bình mô
hình train trên các fold, nó refit các thành viên trên toàn bộ train, vẫn phối nhiều seed.
Với các cây cần chọn số vòng, notebook chạy pilot, lấy trung vị số vòng tốt rồi nhân 1,10.
Ví dụ C2 cuối cùng dùng 844 vòng. Đây là policy có code và artifact rõ, nhưng multiplier
không phải một giá trị tối ưu đã được chứng minh.” [Sự thật từ repo: V51-src cells10–12;
`V5.1.zip::s6e11_v5/full/refit/refit.json`; Suy luận: giới hạn diễn giải heuristic.]

“Khi vào tầng phối, V5.1 giữ OOF V3 và thay phần test bằng test mới từ full refit. Cuối cùng
có hiệu chỉnh Platt, tức ánh xạ score qua hàm logistic để có thang xác suất. Hệ số dương
làm phép đổi đơn điệu nên không tự thay thứ hạng hay tăng AUC của cùng vector score.
Đây là lý do phải phân biệt cải thiện xác suất với cải thiện xếp hạng.” [Sự thật từ repo:
V51-src cell5 và cell12; Kiến thức nền: ánh xạ đơn điệu.]

“Public V5.1 được ghi là 0,95123, cao hơn V3. Tuy nhiên V5.1 chưa có OOF mới phản ánh toàn
bộ policy full refit, nên em để ô đó trống. Ảnh submission có số 0,94843 nhưng thiếu tên
cột; em chưa gọi nó là private khi chưa có bằng chứng bổ sung.” [Sự thật từ repo: Public;
`reports/V51_Model_Analysis_20261212.md`, mục kết quả.]

**Kết, slide 14–15.** “Dự án cũng có những hướng không giúp: ví dụ bỏ nhóm lead2 ở V4.1
làm ensemble giảm còn 0,95106075; bổ sung EBM và digit ở V6 có pooled gain nhưng chỉ thắng
ba trên năm fold nên không qua gate. Các kết quả này giúp tránh kể mọi thay đổi như thành
công. Điều em rút ra là phải đánh giá thay đổi trong đúng ensemble, đúng dữ liệu và đúng
vai trò sử dụng.” [Sự thật từ repo: V4.1_screen.json và V6 screening.csv, simplex_EBM_Digit;
Suy luận: bài học thực hành.]

“Bước tiếp theo em ưu tiên một đánh giá end-to-end cho policy refit, cùng với artifact có
ID, fold và checksum rõ để tái lập. Kết quả hiện có ủng hộ câu nói public tăng; chúng chưa
đủ để nói chắc private tăng hay toàn pipeline hoàn toàn không thiên lệch.” [Suy luận về
hướng tiếp; giới hạn nguồn được phân tích ở [05](05_limitations_and_future.md).]

<a id="five"></a>
## Kịch bản rút gọn khoảng 5 phút

“Dự án xếp hạng giao dịch theo nguy cơ gian lận. Train có 699.960 hàng, trong đó 11.689 hàng
gian lận; test có 299.984 hàng. Vì nhãn dương ít, metric chính là ROC-AUC: khả năng xếp một
hàng gian lận cao hơn một hàng bình thường. AUC tốt chưa đồng nghĩa xác suất đã chuẩn,
và public tốt hơn chưa đảm bảo private tốt hơn.” [Sự thật từ repo: `data/*.csv`,
`_evidence/full/facts.json`; Kiến thức nền: ý nghĩa metric và leaderboard.]

“Luồng chuẩn gồm Frozen V1, research V3 và V5.1 full refit. Research V3 được archive dưới
tên release V2. Em xác định bằng artifact và đối chiếu file, không chỉ bằng tên phiên bản.
NB37 là một nhánh ML/DL khác, không phải bước sinh ra V5.1.” [Sự thật từ repo: Lineage;
canonical flow §§1–4; `reports/69_NB37_Architecture_and_Results_20261211.md`.]

“V1 dùng GLM, LightGBM và XGBoost. GLM là hồi quy logistic có các biến đổi để biểu diễn
quan hệ cong, còn cây học thêm các luật phân nhánh. V1 phối thứ hạng với trọng số GLM
45%, XGBoost 35%, LightGBM 20%. Điểm cần cẩn thận là target encoding dùng nhãn: encoder
phải fit trong train fold. Code có xử lý này, nhưng không đủ để nói toàn bộ pipeline không
có giới hạn; chẳng hạn spline V1 fit trên toàn X trước outer fold.” [Sự thật từ repo:
V1-src cells6,8,12,20; Kiến thức nền: vai trò các mô hình.]

“V3 tăng bank lên mười thành viên và dùng GLM làm điểm nền cho một số cây. Đó là offset:
cây học phần điều chỉnh trên log-odds của GLM. Sau khi tạo OOF, nghĩa là dự đoán cho từng
hàng từ mô hình base chưa train hàng ấy, V3 học trọng số phối không âm tổng bằng một.
Tầng này tối ưu loss logistic có điều chuẩn. Nó không trực tiếp tối ưu AUC, và cross-fit meta
trên bank cố định chưa tương đương nested toàn pipeline.” [Sự thật từ repo: V3-src
cells7,9,11,13,15,17; Summary.members; Kiến thức nền: OOF/offset/meta.]

“Kết quả lưu cho thấy OOF tăng từ 0,95089886 ở V1 lên 0,95107708 ở V3; public tăng từ
0,95069 lên 0,95092. Biểu đồ fold cho thấy mức tăng không đều. Biểu đồ trọng số không phải
phần trăm đóng góp vào AUC: một thành viên còn ảnh hưởng gián tiếp qua offset, và các
thành viên có tương quan cao.” [Sự thật từ repo: Summary và Public; manifest/OOF V3;
Kiến thức nền: giới hạn của trọng số.]

“V5.1 không thay bài toán hay thêm một tầng deep learning mới. Nó chủ yếu train lại thành
viên trên toàn train để tạo test mới, dùng nhiều seed và policy số vòng lấy từ pilot.
Tầng phối vẫn học trên OOF V3. Cuối pipeline có Platt calibration để đổi thang score thành
xác suất; hệ số dương nên không tự tăng AUC bằng việc đổi thứ tự.” [Sự thật từ repo:
V51-src cells5,10–12.]

“Public V5.1 được ghi là 0,95123. Đây là kết quả quan sát được. Em chưa có OOF mới của
toàn bộ full-refit policy, nên không dùng OOF V3 làm bằng chứng full refit chắc chắn cải
thiện. Ảnh có số 0,94843 chưa thấy header, nên em cũng chưa gán nó là private.”
[Sự thật từ repo: Public; `reports/V51_Model_Analysis_20261212.md`.]

“Không phải thay đổi nào cũng giúp. V4.1 bỏ lead2 làm ensemble kém đi; V6 thêm EBM+Digit
có pooled gain nhưng chưa đủ ổn định theo gate đã dùng. Bài học là đo đúng thay đổi, không
đánh đồng nhiều mô hình với nhiều thông tin độc lập, và không gọi một kết quả public là
bằng chứng tổng quát hóa. Bước tiếp theo nên kiểm chứng full policy trên nhãn được giữ
ngoài toàn bộ quá trình fit, đồng thời hoàn thiện export artifact để chạy lại có thể kiểm
được.” [Sự thật từ repo: V4.1_screen.json; V6 screening.csv. Suy luận: bài học và đề xuất.]

<a id="qa"></a>
## 30 câu hỏi và câu trả lời gợi ý

Mỗi câu trả lời phân biệt phần khái niệm và phần đã quan sát. Không nhận một đề xuất tương
lai là việc đã làm.

### Q01. Vì sao không báo accuracy?

**[Kiến thức nền]** Với nhãn dương hiếm, luôn đoán âm vẫn có accuracy cao. ROC-AUC kiểm
thứ tự mà không khóa một ngưỡng. **[Sự thật từ repo]** Dương **11.689/699.960**; nguồn:
`data/train.csv`, kiểm lại trong `_evidence/full/facts.json`.

### Q02. Các cột có phải dữ liệu khách hàng thực không?

**[Sự thật từ repo]** Có schema giao dịch và notebook mô tả dữ liệu tổng hợp, nhưng chưa có
script sinh gốc hoặc nguồn chứng minh chính xác generator. Không khẳng định dùng CTGAN
chỉ từ một đoạn mô tả. Nguồn: V1-src cell0 và data cells; [08](08_inconsistencies_and_gaps.md).

### Q03. Có missing không và đã impute thế nào?

**[Sự thật từ repo]** Đọc lại CSV hiện có cho thấy **0** ô thiếu trong train/test; điều này
không có nghĩa mọi cột có ý nghĩa nghiệp vụ hoàn hảo. Nguồn: `_evidence/full/facts.json`,
missing_by_column; nguồn gốc `data/train.csv`, `data/test.csv`.

### Q04. Vì sao chia stratified và dùng seed?

**[Kiến thức nền]** Stratification giúp giữ tỷ lệ nhãn giữa các fold; seed cố định phần ngẫu
nhiên do splitter kiểm soát. **[Sự thật từ repo]** Core dùng outer **5-fold**, seed **42**;
V1-src cell10, V3-src cells2,4. Seed này không tự cố định mọi encoder và estimator.

### Q05. Target encoding có đưa nhãn vào input không?

**[Kiến thức nền]** Có dùng nhãn để học thống kê nhóm, nhưng phải học bằng phần train của
fold. **[Sự thật từ repo]** Encoder có làm trơn và cross-fit ở core; V1-src cells8,12,
V3-src cells6,9,11. Không nói toàn bộ nghiên cứu đã nested hoàn toàn.

### Q06. Tại sao thêm frequency encoding?

**[Kiến thức nền]** Tần suất cho biết nhóm phổ biến hay hiếm, khác với rủi ro theo nhãn.
**[Sự thật từ repo]** V1 GLM tạo frequency cạnh TE; V1-src cell12. **[Suy luận]** Có thể giúp
mô hình phân biệt cùng TE nhưng mức hỗ trợ khác nhau; chưa có ablation riêng chứng minh.

### Q07. GLM có phải chỉ là một đường thẳng?

**[Kiến thức nền]** Nó cộng tuyến tính các cột đã biến đổi trên log-odds, còn spline/log/TE
có thể tạo quan hệ phi tuyến với biến gốc. **[Sự thật từ repo]** V1-src cell12 và V3-src
cell9 có các khối này; không gọi spline API là natural cubic khi chưa có ràng buộc biên.

### Q08. LightGBM, XGBoost, CatBoost khác nhau ở đâu?

**[Kiến thức nền]** Cùng là boosting cây, nhưng khác cách dựng cây, objective và xử lý đầu
vào. **[Sự thật từ repo]** Các cấu hình dùng trong dự án khác cả leaf/depth, offset và seed;
V3-src cells11,13,15. Không quy chênh lệch AUC cho riêng tên thư viện.

### Q09. Vì sao cây nông vẫn có ích?

**[Sự thật từ repo]** B2/B3 dùng cây ít lá hoặc depth nhỏ; V3-src cell11. **[Suy luận]** Đây
là mức điều chuẩn có thể hợp dữ liệu, nhưng chưa có ablation độ sâu đủ để nói đó là tối ưu.

### Q10. GLMBoost có phải mô hình GLM khác không?

**[Kiến thức nền]** Ở đây là cây có điểm nền từ GLM rồi học điều chỉnh, không đơn giản là
một GLM thêm tên. **[Sự thật từ repo]** B6/C2/D2 nhận margin; V3-src cells9,11,13,15.

### Q11. Vì sao phải tạo margin trong inner fold?

**[Kiến thức nền]** Cây không nên học từ điểm GLM in-sample của chính hàng đang train nếu
muốn mô phỏng điểm nền trên hàng mới. **[Sự thật từ repo]** V3-src cell9 tạo inner OOF margin;
fallback khi thiếu cache có hành vi khác cần kiểm, xem [08](08_inconsistencies_and_gaps.md).

### Q12. Nhiều seed có tạo thêm dữ liệu không?

**[Kiến thức nền]** Không; nó tạo nhiều lần học ngẫu nhiên từ cùng dữ liệu rồi phối để giảm
nhạy với một lần fit. **[Sự thật từ repo]** V3 seed bank được khai báo ở cell2; B5 dùng subset
của B6, cell11, nên không phải hai nguồn hoàn toàn độc lập.

### Q13. OOF có nghĩa là toàn hệ thống không thấy nhãn validation?

**[Kiến thức nền]** OOF base chỉ đảm bảo hàng đó không nằm trong fit base tương ứng, nếu
preprocessing cũng đúng scope. **[Sự thật từ repo]** V3 meta dùng bank cố định và có chọn
rule trên OOF; V3-src cell17. Không nâng phát biểu base OOF thành bảo đảm cho mọi tầng.

### Q14. Blending và stacking khác nhau thế nào?

**[Kiến thức nền]** Blending là phối score; stacking dùng một mô hình học cách phối từ đầu
ra mô hình khác. **[Sự thật từ repo]** V1 rank blend cố định ở cell20; V3 simplex meta học
trọng số ở cell17. Trong cách gọi rộng, stacking cũng là một dạng ensemble phối score.

### Q15. V3 có trực tiếp tối ưu AUC không?

**[Sự thật từ repo]** Bộ tối ưu trọng số dùng logistic loss có L2, ràng buộc simplex, rồi
đánh giá/chọn theo các score ghi trong cell17. Không được nói objective ấy là AUC.
Nguồn: V3-src cell17, hàm fit_simplex và phần chọn method.

### Q16. Trọng số thấp nghĩa là mô hình không cần thiết?

**[Kiến thức nền]** Không; weight phụ thuộc thang và các thành viên khác. **[Sự thật từ repo]**
A3 còn cung cấp offset, B5/B6 chia sẻ seed; V3-src cells9,11. Cần ablation đúng pipeline để
kết luận có thể bỏ. Mean weights có trong manifest/Summary.

### Q17. Tương quan thấp có đảm bảo blend tốt hơn không?

**[Kiến thức nền]** Không; một vector nhiễu có thể ít tương quan nhưng vô ích. Cần vừa có
tín hiệu vừa bổ sung lỗi. **[Sự thật từ repo]** Ma trận ở hình được tính lại từ OOF V3,
`_evidence/full/facts.json`; không phải ma trận tương quan với nhãn.

### Q18. AUC V3 có tốt hơn V1 trên tất cả fold không?

**[Sự thật từ repo]** Trong Summary, các cặp win_folds/v1_folds đều tăng, nhưng có fold tăng
rất ít. Pooled **0,9510770826396684** so với **0,9508988577291527**. Đây là mô tả kết quả
legacy đã lưu, chưa gồm bất định của toàn quá trình chọn mô hình.

### Q19. P-value bootstrap có chứng minh mô hình chắc chắn tốt hơn không?

**[Sự thật từ repo]** Summary ghi bootstrap **1.000** mẫu với p **0,008**.
**[Kiến thức nền]** Nó điều kiện trên prediction đã fit và protocol đã chọn; không tự hiệu
chỉnh cho mọi lần thử hoặc chứng minh private gain. Nguồn: Summary.bootstrap_1000.

### Q20. Full refit là train tiếp checkpoint cũ?

**[Sự thật từ repo]** V5.1 tạo fit trên toàn train theo adapter của notebook; không phải chỉ
đọc một CSV cũ rồi đổi tên, cũng chưa có bằng chứng continuation tất cả fitted objects cũ.
Nguồn: V51-src cells10–12; `V5.1.zip::s6e11_v5/full/refit/refit.json`.

### Q21. Vì sao full refit dùng fixed rounds?

**[Kiến thức nền]** Khi dùng toàn train không còn fold validation cố định để early-stop như
cũ. **[Sự thật từ repo]** Notebook lấy median pilot nhân **1,10**; V51-src cells11–12.
**[Suy luận]** Đây là heuristic chuyển quy mô train, chưa chứng minh tối ưu.

### Q22. CV V5.1 bằng bao nhiêu?

**[Sự thật từ repo]** Chưa có OOF mới cho toàn full-refit policy trong artifact đã kiểm.
OOF dùng để phối vẫn là V3; V51-src cells5,12. Vì thế không gán **0,95107708** thành một
CV độc lập của V5.1. Nguồn bổ sung: Lineage, phần reuse OOF.

### Q23. Calibration có làm AUC tăng không?

**[Kiến thức nền]** Một ánh xạ tăng nghiêm ngặt bảo toàn thứ hạng. **[Sự thật từ repo]**
Platt có kiểm hệ số dương; V3-src cell19 còn assert AUC không đổi. V51-src cell5 có cùng
nguyên tắc. Cải thiện thang xác suất phải được đánh giá trên nhãn ngoài fit calibration.

### Q24. Full-refit-only có chắc tốt hơn fold averaging không?

**[Sự thật từ repo]** Public V3 **0,95092**, V5.1 **0,95123**, nhưng thiếu validation riêng
của policy. **[Kiến thức nền]** Train nhiều hơn có thể giảm sai số ước lượng, trong khi
fold averaging có lợi về phương sai; cần đo đúng bài toán. Nguồn: Public; V51-src cell12.

### Q25. File cạnh submission V5.1 có phải một V3 mới không?

**[Sự thật từ repo]** `submission_v3_fold_average.csv` có khác byte so với V3 gốc nhưng dự
đoán chỉ chênh tối đa khoảng **1,45×10^-15** do xuất số; không có bằng chứng một cải tiến
khác. Nguồn: Lineage, đối chiếu CSV trong ZIP V5.1 và research_v3.

### Q26. Có thể Run All V3 rồi V5.1 ngay không?

**[Sự thật từ repo]** V3-src register_model ở cell7 giữ array trong bộ nhớ; cell21 xuất CSV,
không xuất đủ bank NPY/NPZ/manifest mà V51-src cell5 đòi. Cần bridge export hoặc input
bank lịch sử đúng contract. Đây là khoảng trống kỹ thuật, không phải kết luận về AUC.

### Q27. Kết quả inner3/inner5 có phải OOF của GM80+V51 không?

**[Sự thật từ repo]** Không. V7.3 so stack GM trên **10** outer folds, kết quả
**0,95129101/0,95127991**; AGENTS và V7.3 comparison_summary.json. Blend B cần OOF các
thành phần cùng ID/fold/protocol; chưa có bằng chứng matched OOF cho B.

### Q28. Tại sao không đưa NB37 vào giữa V3 và V5.1?

**[Sự thật từ repo]** NB37 rebuild hệ ML/DL với RealMLP, EBM và các pillar, có lịch sử và
meta riêng. V5.1 dùng bank V3, không dùng output NB37. Nguồn: V51-src cell5;
`reports/69_NB37_Architecture_and_Results_20261211.md`; canonical flow.

### Q29. Những thử nghiệm nào cho thấy thêm độ phức tạp chưa đủ?

**[Sự thật từ repo]** V4 ablation không qua gate; V6 EBM+Digit pooled tăng nhưng chỉ
**3/5** folds thắng; V6 screening.csv. ExtraTrees V5.5 có báo cáo giảm, còn EBM ở V5.5
thiếu dependency nên chưa chạy, không gọi chung là model thất bại. Nguồn: [05](05_limitations_and_future.md).

### Q30. Muốn chứng minh bước tiếp theo thì cần gì?

**[Suy luận]** Khóa một recipe trước, đánh giá full policy trong outer-held cùng ID/fold/seed,
giữ mọi học từ nhãn trong outer train, lưu OOF và điểm từng fold. **[Sự thật từ repo]**
Đó là phần còn thiếu hiện tại, không phải notebook đã chạy; căn cứ V51-src cells5,12,
AGENTS và [05](05_limitations_and_future.md).

<a id="dont"></a>
## 8 điều không nên khẳng định

| Mã | Tránh nói | Nói đúng mức bằng chứng |
|---|---|---|
| D01 | “V3 chắc chắn là notebook GLM_Research_v3.” | Tên V3 canonical được xác nhận bằng archive và artifact; các namespace khác có bản đồ riêng. Nguồn: canonical flow, Lineage |
| D02 | “Toàn bộ hệ thống zero leakage, nested hoàn toàn.” | Có fold-local TE và inner margins, cùng các giới hạn spline/meta/selection đã nêu. Nguồn: V1-src cell6; V3-src cell17 |
| D03 | “V5.1 có CV 0,95107708, tăng nhờ full refit.” | Đây là OOF V3, V5.1 chưa có OOF riêng của policy. Nguồn: V51-src cells5,12; Summary |
| D04 | “Platt calibration làm ROC-AUC tăng.” | Với slope dương, nó giữ thứ hạng của cùng score. Nguồn: V3-src cell19; V51-src cell5 |
| D05 | “Trọng số blend là phần trăm đóng góp vào AUC.” | Weight phụ thuộc chuẩn hóa và tương quan; cần ablation để đo đóng góp. Nguồn: V3-src cells9,17 |
| D06 | “0,94843 trên ảnh chắc chắn là private của V5.1.” | Cần ảnh có header hoặc export lịch sử nộp bài; ảnh hiện tại chưa xác minh vai trò cột. Nguồn: reports/V51_Model_Analysis_20261212.md |
| D07 | “Run All V3 rồi V5.1 nguyên trạng là raw-scratch hoàn chỉnh.” | Còn thiếu export bank/checkpoint theo contract V5.1. Nguồn: V3-src cells7,21; V51-src cell5 |
| D08 | “Mọi phiên bản sau đều tốt hơn và generator chắc là CTGAN.” | Có ablation giảm/không chạy, và chưa thấy generator gốc; cần chỉ ra source cho từng kết luận. Nguồn: V4 screens; V5.5 thiếu dependency; [08](08_inconsistencies_and_gaps.md) |

<a id="review"></a>
## Một câu cho mỗi khái niệm để ôn nhanh

**[Kiến thức nền]** Đây là định nghĩa, không phải các thành tích mới. Vị trí thực tế của từng
kỹ thuật được ghi chi tiết trong [từ điển](07_glossary.md) và [mô hình](03_models.md).

| Khái niệm | Một câu |
|---|---|
| ROC-AUC | Xác suất xếp một hàng dương trên một hàng âm, tính nửa điểm cho hòa |
| OOF | Điểm của một hàng train do mô hình base chưa train trên hàng đó tạo ra |
| Fold | Một phần dữ liệu luân phiên được giữ ngoài để kiểm tra |
| Seed | Giá trị khởi tạo một nguồn ngẫu nhiên cụ thể, không bảo đảm mọi thứ tái lập |
| TE | Thống kê rủi ro theo nhóm học từ nhãn, phải kiểm soát scope và smoothing |
| Spline | Các hàm cơ sở giúp mô hình tuyến tính biểu diễn đường cong |
| GLM | Mô hình cộng trên thang liên kết; ở đây chủ yếu là logistic regression |
| GBDT | Nối tiếp cây để sửa loss của ensemble hiện tại |
| Offset/margin | Điểm nền trên thang log-odds để mô hình sau học phần điều chỉnh |
| Multi-seed | Phối nhiều lần fit với ngẫu nhiên khác nhau trên cùng dữ liệu |
| Rank blend | Phối vị trí tương đối thay cho thang score gốc |
| Stacking | Học một mô hình phối từ đầu ra các mô hình khác |
| Simplex | Miền trọng số không âm, tổng bằng một |
| Calibration | Đổi điểm thành thang xác suất phù hợp hơn, cần validation riêng |
| Full refit | Fit lại trên toàn train theo recipe đã chọn để dự đoán dữ liệu mới |
| Early stopping | Dừng theo chất lượng validation, thay vì số vòng khóa trước |
| Ablation | Thay hoặc bỏ đúng một thành phần để kiểm đóng góp trong protocol |
| Bootstrap | Lấy mẫu lại để mô tả bất định trong phạm vi được lấy mẫu |
| Public/private | Hai phần nhãn test ẩn được dùng chấm ở các giai đoạn khác nhau |
| Leakage | Thông tin ngoài phạm vi cho phép lọt vào bước fit hay chọn mô hình |

Đối chiếu lần cuối bằng [verification log](99_verification_log.md), không học thuộc những
con số chưa có nguồn cạnh bên.
