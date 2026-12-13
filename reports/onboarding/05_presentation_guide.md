# Cẩm nang trình bày dự án

[Về tổng quan](PROJECT_OVERVIEW.md) · [Mô hình](02_models.md) · [Timeline](03_timeline.md) · [Từ điển](06_glossary.md)

Mục lục: [11. Kịch bản năm phút](#s11) · [Hai mươi câu hỏi](#questions) · [Năm điều không nên khẳng định](#avoid) · [Chuẩn bị trước buổi báo cáo](#prepare).

<a id="s11"></a>
## 11. Kịch bản thuyết trình khoảng năm phút

Các mốc thời gian là gợi ý phân bổ bài nói, không phải runtime thí nghiệm. Có thể đọc các đoạn trong ngoặc kép thành lời; các dòng nguồn để người trình bày chuẩn bị và trả lời khi được hỏi.

### 0:00–0:40 — Bài toán

“Dự án giải bài toán xếp hạng rủi ro gian lận của giao dịch thẻ trong Kaggle Playground Series S6E11. Mỗi giao dịch có các thông tin như số tiền, thời gian, merchant, thiết bị và cờ rủi ro. Mô hình xuất xác suất vào cột is_fraud. Train có gần bảy trăm nghìn dòng nhưng gian lận chỉ khoảng 1,67%, nên chúng em tập trung vào khả năng xếp gian lận cao hơn hợp lệ, đo bằng ROC-AUC.”

Nguồn số chính xác: 699.960 train,11.689 positives; [data/train.csv](../../data/train.csv), [_audit/data_profile.json](_audit/data_profile.json). Tên/metric: NB01 cell0, references/Grandmaster cell0.

### 0:40–1:20 — Vì sao có nhiều phiên bản?

“Dự án bắt đầu bằng Grandmaster gốc và blend cố định với V5.1 full refit. Sau đó nhóm thử các cách biểu diễn chữ số, mật độ cục bộ, tương tác và nhiều họ mô hình. Không phải mọi ý tưởng đều được giữ: có bản tăng OOF nhưng giảm public, có bản tăng public mà giảm private. Vì thế báo cáo phân biệt rõ dự đoán kiểm chéo, điểm public và điểm private.”

Nguồn: AGENTS; experiment_history NB12; [reports/36_NB35_FULL_Decision_20261207.txt](../36_NB35_FULL_Decision_20261207.txt). Không kể rằng tất cả notebook nối tiếp nhau hoặc tất cả đã chạy FULL.

### 1:20–2:15 — Giới thiệu champion đúng tên

“Bản có CSV và private cao nhất được người dùng báo trong hồ sơ là notebook 37, file submission_c68_50_m50.csv, đạt 0,94882. Nó phối 50% C68 và 50% M_rebuilt trên thang logit. C68 là một ensemble có sẵn; M là một pipeline khác được huấn luyện lại vì CSV ML/DL lịch sử không còn. Notebook37 chỉ train lại M, sau đó phối hai dự đoán đã căn chỉnh bằng ID.”

Nguồn: [reports/40_NB37_FULL_Results_20261208.txt](../40_NB37_FULL_Results_20261208.txt); NB37 cell6,8. Khi nói “tốt nhất”, thêm “private đã báo, có CSV” để tránh nhầm mốc public NB24.

### 2:15–3:20 — Giải thích mô hình bằng sơ đồ

“M có một GLM tạo điểm nền cho residual XGBoost. Cùng với residual XGBoost, ba pillar khác là standalone XGBoost, RealMLP và EBM tạo bốn dự đoán đầu vào cuối. Các feature gồm giá trị gốc, chữ số, tỷ lệ gian lận theo khóa được cross-fit, tần suất và độ lệch theo nhóm. Hai meta-model học cách phối các prediction: một mô hình học phần chênh so với nền, một mô hình học từ thứ hạng. M còn phối dự đoán CV với full refit. Cuối cùng mới phối M với C68.”

Dùng [Mermaid pipeline](02_models.md#pipeline). Nguồn: NB37 ORIGINAL_CELLS[6,9,11,13,15,17,19]. Giải thích OOF khi được nhắc: prediction của dòng train từ model chưa học dòng đó. Không gọi GLM hỗ trợ là cột thứ năm trong CORE4.

### 3:20–4:20 — Kết quả và ý nghĩa

“C68 riêng đạt private 0,94868 theo điểm được cung cấp. Blend75/25 đạt 0,94880 và50/50 đạt 0,94882, tăng0,00014 so với C68. OOF khoảng0,951774 là của riêng M, không phải của blend cuối. Mốc public cao nhất được giữ riêng ở notebook 24 là0,95239. Chúng em không so hai loại điểm như cùng một tập test, và chưa có nhãn private để kết luận mức tăng nhỏ có ý nghĩa thống kê.”

Nguồn: reports/40; [reports/64_Best_Version_Reanalysis_20261210.txt](../64_Best_Version_Reanalysis_20261210.txt). Không đọc điểm M lịch sử0,94862 thành điểm M_rebuilt.

### 4:20–5:00 — Tái lập và giới hạn

“Notebook37 tự chứa mã M; đầu vào bắt buộc là dữ liệu cuộc thi và đúng C68 CSV. Có kiểm hash, ID, range và checkpoint để tiếp tục khi ngắt. Lần FULL nhận được mất khoảng 3 giờ 50 phút trên Tesla T4. Giới hạn chính là chưa có OOF tương thích cho toàn blend và tầng meta tái dùng global baseOOF. Validation toàn recipe đã có notebook 44 nhưng kết quả hiện tại còn partial, nên không trình bày như một phép xác nhận hoàn tất.”

Nguồn: run_summary NB37 elapsed13.784,854s; reports/40; [reports/68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt](../68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt). Kết thúc ở mức bằng chứng đang có, không hứa lần chạy mới sẽ giữ nguyên điểm.

<a id="questions"></a>
### 11.1 Hai mươi câu hỏi có thể được hỏi

**1. Dự án dự đoán cái gì?**

Xác suất một giao dịch là gian lận, nhãn train `is_fraud`, output cùng tên cột ở test. Đây là phân loại nhị phân trên dữ liệu bảng, không phải hệ chặn giao dịch đã triển khai. Nguồn: NB37 ORIGINAL_CELLS[4,19], cell8.

**2. Vì sao không chỉ báo accuracy?**

Gian lận chỉ11.689/699.960, khoảng 1,67%. Accuracy dễ cao khi chủ yếu đoán lớp hợp lệ. Metric repo sử dụng là ROC-AUC, đo thứ hạng các cặp gian lận–hợp lệ. Nguồn: data/train.csv; `_audit/data_profile.json`; references/Grandmaster cell0. Không nói AUC bằng tỷ lệ giao dịch được phân loại đúng.

**3. A và B trong dự án là gì?**

A là exact `kaggle_inputs/gm_test.csv`. B là `sigmoid(.8*logit(A)+.2*logit(V5.1_full_refit))`. V5.1 phải là `v51_refit_test.csv`, không phải fold-average CSV nằm cạnh nó trong archive. Nguồn: [AGENTS.md](../../AGENTS.md); NB00 cell1–4.

**4. Notebook37 có train lại Grandmaster không?**

Không. Nó đọc C68 CSV đã có, train lại M từ source nhúng rồi phối. C68 cũng không phải A Grandmaster gốc; hai nguồn có SHA/recipe khác nhau. Nguồn: NB37 cell0,8; reports/38.

**5. Vì sao gọi là “50/50 ML/DL” mà không chia nửa số mô hình?**

50/50 là trọng số của hai endpoint C68/M trên logit. Mỗi endpoint lại là một ensemble nhiều nhánh. Không được hiểu50% cây và 50% neural hay chia đều các pillar. Nguồn: NB37 cell8; ORIGINAL_CELLS[17,19]; reports/69.

**6. Bốn pillar cuối của M là gì? GLM ở đâu?**

F02e residualXGB, F03a standaloneXGB, F04c RealMLP và F03b EBM. F01e GLM tạo offset/base_margin cho F02e và được báo metric riêng; không là cột thứ năm của CORE4. Nguồn: NB37 ORIGINAL_CELLS[9,17].

**7. OOF là gì và dự án tạo như thế nào?**

M dùng10-fold StratifiedKFold seed 2026. Mỗi fold được model học trên các fold còn lại dự đoán, ghép lại đúng ID thành OOF. Nhãn/ID/fold được xuất theo dòng. Tầng meta còn có giới hạn riêng khi tái dùng global baseOOF. Nguồn: ORIGINAL_CELLS[4,9–17]; `mldl_oof_with_ids.csv`.

**8. Có leakage không?**

Không nên trả lời tuyệt đối “hoàn toàn không”. Source giữ fraud labels của outer validation ngoài base fitting, nhưng báo cáo đã chỉ ra rủi ro global-baseOOF ở meta, TE trước inner early stopping và một số inner-offset dependencies C68. Chưa đo được mức/hướng bias; cũng không có bằng chứng dùng test labels. Nguồn: reports/64; NB37 ORIGINAL_CELLS[9,11,17]; C68 source cell12,18,20,22.

**9. Tại sao dùng chữ số thập phân, có phải mẹo lấy nhãn không?**

Source tách phần nguyên, cents, tenths, lead digits và chuỗi phần thập phân từ các giá trị đã quan sát. Bản thân phép tách không dùng nhãn; TE sau đó có dùng nhãn và phải fit đúng scope. Repo mô tả dấu vết lượng tử hóa, nhưng chưa chứng minh biết bộ sinh hoặc quan hệ nhân quả. Nguồn: NB37 ORIGINAL_CELLS[5,6]; reports/18, eda_master_report_gm80.

**10. AUX có phải mô hình phụ đoán fraud không?**

Ở M, AUX regressors dự đoán velocity và log-amount bằng các predictor khác, bỏ cột mục tiêu phụ khỏi input tương ứng. Prediction/residual cộng với groupz-score tạo10feature. Chúng không học fraud target. Nguồn: ORIGINAL_CELLS[6,7].

**11. Target encoding có gì nguy hiểm?**

Nếu tính tỷ lệ fraud của một nhóm có chứa chính nhãn dòng cần kiểm thì thông tin đáp án có thể lọt vào feature. M dùng inner crossfit cho training TE và outer-fit map cho query. Tuy vậy crossfit ở một tầng chưa tự bảo đảm mọi tầng phía sau fully nested. Nguồn: ORIGINAL_CELLS[6,9,11,17].

**12. Vì sao dùng cả mô hình đơn có AUC thấp hơn?**

Mô hình đơn có thể sai khác các mô hình mạnh hơn ở những dòng khác, nên vẫn bổ sung tín hiệu khi phối. M LOFO ghi gain nội bộ khi giữ RealMLP/EBM dù AUC riêng thấp hơn XGB. Đây là evidence của meta hiện tại, không phải đóng góp private đã cô lập. Nguồn: `mldl_training_metrics.json`, `pillars`, `lofo`; ORIGINAL_CELLS[17].

**13. Deep learning đóng góp bao nhiêu vào kết quả0,94882?**

Chưa định lượng được riêng trên private. LOFO bỏ RealMLP giảm khoảng47ppm trong M legacy metaCV; TabM C68 có weight in làm tròn0,00000. Champion thay cả hai recipe endpoints nên không thể quy gain0,00014 cho riêng neural. Nguồn: metrics M `lofo.F04c`; reports/38,40,64.

**14. Các trọng số tối ưu bằng AUC hay logloss?**

Residual-decomposition meta M tối ưu binary logloss có L2 và bounds; rank-logit meta là LogisticRegression. Hai meta phối50/50, M phốiCV/refit50/50; tỷ lệ ngoài C68/M75/25 và50/50 là cố định trước thử, không tối ưu bằng blendOOF. Nguồn: ORIGINAL_CELLS[17,19]; cell8; reports/38.

**15. Vì sao coefficient F02e bằng0 mà vẫn gọi nó là nền?**

Vì code dùng `b=z_F02e` và học `b+Σw_j(z_j-b)`. Cột F02e-b bằng0 nên coefficient in0; b vẫn có trong công thức. Hệ số nền khai triển khoảng0,481806 từ meanweights làm tròn. Nguồn: ORIGINAL_CELLS[17]; metricsM `weights`.

**16. Full refit có được lấy điểm train làm OOF không?**

Không. Full refit học toàn train để predict test, còn OOF phải giữ dòng đang đo ngoài fitting. NB37 M cuối phối logit50%CV10 và 50%fullrefit; OOF metaCV không trực tiếp kiểm công thức test đó. Nguồn: AGENTS; ORIGINAL_CELLS[19]; reports/40.

**17. Đã chứng minh50/50 là tỷ lệ tốt nhất chưa?**

Chỉ là tốt nhất trong các file có điểm private được báo: C68 riêng 0,94868;75/25 = 0,94880;50/50 = 0,94882. Chưa có M riêng và matched validation cho toànblend, không thể suy tỷ lệ tối ưu từ ba điểm này. NB39 thử học scalar không qua gate. Nguồn: reports/40,47.

**18. Sao mốc public 0,95239 không được gọi là champion cuối?**

NB24 là public anchor; NB37 được giữ theo private đã báo. Public/private khác tập nhãn. Chưa có private NB24/A/B để so trên cùng private, nên giữ hai bảng riêng. Nguồn: reports/24,64.

**19. Người khác chạy lại có chắc được0,94882 không?**

Không có bảo đảm. Từ exact endpoint CSV có thể tái tính blend rất sát; train lại có thể đổi vì package/GPU/float32/nondeterminism. NB37 lưu input/source/environment/checkpoint để truy vết. Lần FULL cũ khoảng 3 giờ 50 phút chỉ là số đo đã có. Nguồn: NB37 cell0,8; reports/40; `_audit/verification.json`.

**20. Notebook44 đã xác nhận champion chưa?**

Chưa. Kết quả nhận hiện tại chỉ hoàn tất C68 query outer 0; M còn các unit chưa commit và chưa có query cuối. Chưa đủ cặp prediction để tính AUCblend ở scope đó. Một fold nếu xong cũng chỉ là partial của protocol, không thay đủ các fold. Nguồn: reports/68; NB44 cell0,2,6.

<a id="avoid"></a>
### 11.2 Năm điều KHÔNG nên khẳng định

1. **“Champion có OOF0,951774 và private 0,94882 nên đã fully validated.”** OOF đó thuộc M legacy metaCV; blend cuối chưa có OOF tương thích. Nguồn: reports/40,64.
2. **“Deep learning tạo ra toàn bộ mức tăng0,00014.”** Chưa có ablation private cô lập DL; hai endpoints khác nhiều yếu tố. Nguồn: reports/38,40,64.
3. **“50/50 là tỷ lệ tối ưu toàn cục, cứ tăng M sẽ còn tốt hơn.”** Chỉ hai tỷ lệ blend cố định được thử, M riêng chưa có điểm. Nguồn: reports/38,40.
4. **“0,95239 tốt hơn0,94882 nên NB24 chắc mạnh hơnNB37.”** Đó là public so với private; chưa có điểm cùng tập để kết luận. Nguồn: reports/64.
5. **“Notebook37 tự đủ từ raw data và submission.csv chính là bài0,94882.”** Nó cần exact C68 input; defaultsubmission.csv vẫn là C68 gốc. Nguồn: NB37 cell0,8; reports/40.

<a id="prepare"></a>
### 11.3 Chuẩn bị trước buổi báo cáo

Mở sẵn sơ đồ ở mục6.1, bảng điểm mục7 và hai file `run_summary.json`/`best_measured_reference.json`. File đầu chứng minh training/data/environment/OOF của M; file sau nhận diện CSV có điểm private được báo. Nếu được hỏi thông tin chưa có, nói rõ “hồ sơ hiện tại chưa có” và chỉ đúng artifact cần bổ sung, không suy điểm từ tên file.

Người trình bày nên giải thích được bằng lời: một dòng train trở thành OOF thế nào; ba tầng50/50 khác nhau ở đâu; vì sao ID/hash quan trọng; và vì sao validation của toànrecipe chưa hoàn tất. Không cần thuộc mọi siêu tham số để trả lời bốn câu này, nhưng bảng trong [mục6](02_models.md#s6) có đủ nguồn để tra khi cần.
