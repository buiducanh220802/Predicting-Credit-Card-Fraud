# NB37: kiến trúc, dữ liệu và kết quả để trình bày báo cáo

Ngày tổng hợp: 11/12/2026, Asia/Bangkok. Phạm vi: giải thích notebook và các kết quả đã nhận; không huấn luyện hoặc chọn mô hình mới.

**Bản đạt private cao nhất trong các CSV đã nhận và được người dùng báo điểm là `submission_c68_50_m50.csv`, ROC-AUC 0,94882.** Bản này kết hợp 50% C68 và 50% ML/DL tái huấn luyện trên thang logit. NB37 dùng lại CSV C68 có sẵn, huấn luyện lại nhánh ML/DL, rồi tạo hai tỷ lệ blend cố định.

Notebook: [37_Rebuild_MLDL_Blend_Champion68.ipynb](D:/Antigravity_S6E11/notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb).

## 1. Bức tranh tổng thể

```mermaid
flowchart TD
    C["CSV C68 có sẵn<br/>Ensemble 8 nhánh"] --> B["Blend logit<br/>50% C68 + 50% M"]
    D["Dữ liệu cuộc thi<br/>train, test, sample"] --> M["NB37 tái huấn luyện M<br/>GLM hỗ trợ + CORE4"]
    M --> B
    B --> S["submission_c68_50_m50.csv<br/>Private ROC-AUC 0,94882"]
```

C68 và M đều là hệ ensemble. Vì vậy “50/50” ở đầu ra có nghĩa là chia trọng số cho **hai dự đoán cuối**, không phải chia đều cho tất cả mô hình con hoặc dùng 50% mô hình cây và 50% mạng neural.

C68 là champion cải tiến đã đạt private 0,94868. M, tên đầy đủ trong hồ sơ là `M_rebuilt`, được tái tạo từ notebook ML/DL của thành viên nhóm. CSV ML/DL lịch sử không còn, nên NB37 phải huấn luyện lại toàn bộ nhánh này. Điểm private 0,94862 của CSV lịch sử không được chuyển sang M_rebuilt.

## 2. Dữ liệu và bài toán

| Nội dung | Cấu hình thực tế |
|---|---|
| Bài toán | Dự đoán xác suất giao dịch gian lận, nhãn `is_fraud` |
| Train | 699.960 dòng, 11.689 dòng gian lận, khoảng 1,67% |
| Test | 299.984 dòng |
| Biến đầu vào gốc | 24 biến: 13 số, 5 phân loại, 6 cờ nhị phân |
| ID | Dùng để nhận diện, ghép và kiểm tra thứ tự dự đoán |
| Metric chính | ROC-AUC |
| Đầu ra | Hai cột `id,is_fraud`, đúng thứ tự `sample_submission.csv` |

Các biến số mô tả số tiền, số dư, thời gian từ giao dịch trước, khoảng cách, velocity/risk score, tuổi khách hàng/thẻ và số lần hoạt động. Nhóm phân loại gồm `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`. Sáu cờ gồm giao dịch nước ngoài, merchant mới, VPN, lệch quốc gia IP, lệch địa chỉ và dấu hiệu scam tạo bởi AI.

ROC-AUC đo khả năng xếp một giao dịch gian lận cao hơn một giao dịch hợp lệ. Notebook xuất xác suất liên tục để đánh giá thứ hạng này.

## 3. Nhánh C68 đã dùng những gì?

**NB37 đọc CSV C68 đã được tạo trước đó.** Kiến trúc dưới đây giải thích nguồn của thành phần chiếm 50% đầu ra tốt nhất; NB37 không tái huấn luyện C68 trong lần FULL đã nhận.

| Nhánh C68 | Mô hình và vai trò |
|---|---|
| `enh_dense_glm` | Logistic GLM chính, C=0,0035; làm dự đoán nền |
| `glm_8block_c004` | GLM bổ sung, C=0,0040, target encoding crossfit 8 block |
| `enh_prunedte_res_cb` | CatBoost phần dư, depth 4/5, bổ sung lên logit GLM |
| `enh_prunedte_res_lgb` | LightGBM phần dư, cây 4/6 lá |
| `cal_zerote_res_xgb` | XGBoost phần dư 6 lá; feature không có target encoding, offset từ GLM đã hiệu chỉnh ở nhánh training |
| `stand_lgb_ms` | LightGBM độc lập với target encoding nhiều mức smoothing |
| `stand_cb_ms` | CatBoost độc lập, depth 5/6 |
| `enh_res_tabm16` | Mạng residual TabM 16 head, periodic embeddings và trung bình trọng số các epoch cuối |

C68 khai thác chữ số/phần thập phân, spline, tương tác giữa biến, target encoding Empirical Bayes có smoothing và backoff phân cấp. Nó còn tạo “behavioral surprise” bằng Ridge: dự đoán giá trị thông thường theo ngữ cảnh rồi lấy độ lệch; bổ sung z-score theo nhóm và thống kê trong cửa sổ giá trị lân cận.

Huấn luyện C68 dùng **5-fold StratifiedKFold, seed 42**, hai encoder seed **42/137**. GLM được giải với độ chính xác FP64. Khi tạo test, mỗi nhánh phối **70% full refit + 30% trung bình các fold trên logit**, rồi đưa vào Platt calibration và centered residual stacker. Regularization của stacker được chọn trong 15/30/50; các fold đã lưu đều chọn 15. Full refit dùng scale số vòng 1,25.

TabM đã được huấn luyện, nhưng hệ số production được lưu sau làm tròn là **0,00000**. Chưa thể quy mức tăng private cho TabM. Hệ số GLM nền có thể âm khi khai triển công thức residual stacker; đây là hệ số trên logits đã calibration, không phải tỷ lệ trộn xác suất thông thường.

## 4. Nhánh ML/DL M_rebuilt: đặc trưng và mô hình

### Đặc trưng

| Nhóm | Cách xây dựng và mục đích |
|---|---|
| Giá trị gốc | Giữ số, cờ nhị phân và mã phân loại |
| Chữ số và độ chính xác | Phần nguyên, cents, tenths, chữ số đầu, mod 100/1000 và chuỗi phần thập phân đọc trực tiếp từ CSV |
| Khóa tương tác | Ví dụ merchant × amount, giờ × thứ, auth × CVV retries; tổng cộng 102 integer keys gồm raw/digit/joint keys |
| Target encoding | Tỷ lệ gian lận theo khóa, smoothing về prior; crossfit 5 phần cho training features và pooling chữ số giữa các trường |
| KCNT | Đặc trưng tần suất theo khóa, đo mức phổ biến của giá trị/nhóm |
| Spline và hinge | Cho GLM học quan hệ phi tuyến mềm của số liên tục và encoded features |
| AUX | LightGBM regressors dự đoán `velocity_score` và `log1p(amount_usd)` bằng các biến còn lại; lấy dự đoán và phần dư |
| Z-score theo nhóm | Sáu độ lệch chuẩn hóa theo merchant, auth, channel hoặc device |
| Feature cho RealMLP | Floor của số dưới dạng category, phần thập phân, quantile bins, một số tổ hợp và target encoding crossfit riêng |

102 keys là các khóa phục vụ encoding/count, không phải số cột cuối của mọi mô hình. Hai bài toán AUX tạo 4 cột dự đoán/phần dư; cộng 6 group z-score thành **10 AUX features**. Các regressors AUX học giá trị đầu vào quan sát được, không học nhãn gian lận.

### GLM hỗ trợ và bốn nhánh CORE4

`F01e` là Frontier Dense GLM: logistic regression C=0,05, solver Newton–Cholesky, dùng spline, one-hot, target encoding, count và hinge. GLM này tạo **offset/base_margin** cho XGBoost F02e. Nó có điểm OOF riêng nhưng không được thêm làm cột thứ năm của meta CORE4.

| Nhánh cuối của M | Cấu hình chính | Vai trò |
|---|---|---|
| `F02e` | Residual XGBoost lossguide, 4 lá, learning rate 0,025, lambda 2 | Học phần hiệu chỉnh trên logit Frontier GLM |
| `F03a` | XGBoost độc lập, depth 2, learning rate 0,03, lambda 5 | Học trực tiếp từ raw/TE/count/AUX features |
| `F04c` | RealMLP, hidden 512/256/128, SiLU, periodic embeddings, 3 epochs, n_ens=16 | Bổ sung cách học phi tuyến bằng mạng neural |
| `F03b` | Explainable Boosting Machine, 1.024 bins, 30 interactions, 4 outer bags, tối đa 3 lá | Học các hàm tác động theo biến và tương tác đôi |

EBM dùng raw số, phân loại, cờ và digit features, **không có fraud target encoding trong feature của nhánh này**. Mười digit features được khai báo là continuous trong bản NB37. RealMLP dùng batch size 288 và fixed 3 epochs, không chọn epoch bằng outer-validation labels.

M dùng **10-fold StratifiedKFold, shuffle=True, seed 2026**. Các nhánh GLM/XGBoost bag qua encoder/model seeds **11/42/137**. RealMLP và EBM dùng seed **42 + fold**, full refit seed **2026**; không phải cả bốn nhánh đều được lặp với ba seed giống nhau.

F02e tạo GLM offsets bằng inner 3-fold. Hai XGBoost dùng inner holdout 10% để early stopping, patience 150; sau đó fit lại outer-fit với số vòng đã scale 10/9. Giới hạn chọn vòng lần lượt 4.000 và 5.000; số vòng trung bình thực nhận là **348,2** và **2.430,3**.

## 5. M phối dự đoán qua những tầng nào?

**Tầng meta thứ nhất: residual decomposition.** Lấy logit F02e làm nền, học hệ số cho chênh lệch của các nhánh khác so với nền, tối ưu binary logloss có regularization và ràng buộc hệ số hiệu chỉnh không âm:

```text
z_RD = z_F02e + Σ w_j × (z_j − z_F02e)
```

Trong metrics, weight F02e in bằng 0 vì hiệu `z_F02e − z_F02e` bằng 0. F02e vẫn nằm trong dự đoán nền. Khai triển từ các weight làm tròn của lần chạy này cho hệ số nền khoảng **0,481806**.

**Tầng meta thứ hai: rank-logit logistic.** Chuyển dự đoán của mỗi nhánh thành percentile bằng empirical CDF, lấy logit, rồi dùng LogisticRegression C=0,01. Cách này khai thác thứ hạng bên cạnh mức xác suất. Mapping cho query được xây từ tập meta-training tương ứng.

Hai meta được trộn **50/50 trên logit**. Sau đó, notebook tạo dự đoán từ ensemble 10-fold và từ full-data refit. Các XGBoost full refit dùng số vòng trung bình CV nhân thêm 10/9. Cuối cùng M phối **50% CV + 50% full refit trên logit, sau meta**.

Khi gộp base models, GLM/XGBoost trung bình trên logits; RealMLP/EBM trung bình trên xác suất.

| Tỷ lệ | Hai thành phần được phối | Vị trí |
|---|---|---|
| 70/30 | Full refit / fold average của từng nhánh C68 | Trước meta C68 |
| 50/50 | Residual decomposition / rank-logit | Meta của M |
| 50/50 | Ensemble CV10 / full refit của M | Sau meta của M |
| **50/50** | **C68 / M_rebuilt** | **Blend ngoài cùng đạt private 0,94882** |

## 6. Công thức cuối và lý do thử blend

Với `logit(p) = ln(p/(1−p))` và `sigmoid(z) = 1/(1+exp(−z))`:

```text
p_best = sigmoid(0,5 × logit(p_C68) + 0,5 × logit(p_M))
```

Xác suất được clip ở epsilon 1e-12 trước phép blend ngoài cùng. Công thức này tương đương trung bình nhân odds của hai dự đoán. AUC của blend phải được đo từ thứ hạng đầu ra; không tính bằng trung bình hai AUC đầu vào.

C68 và M khác họ mô hình, feature engineering, cách chia fold và meta. Đây là cơ sở thử bổ sung tín hiệu giữa hai cấu trúc. Trên test, Spearman giữa C68/M khoảng **0,993594**; trong top 2% gồm 6.000 ID, hai nguồn khác **337 ID mỗi phía**. Bản blend 50/50 đổi **164 ID mỗi phía** so với C68 trong nhóm này. Các số đó chứng minh dự đoán có khác biệt; chưa đo được sai số độc lập khi test không có nhãn.

NB37 khóa hai tỷ lệ **75%C68/25%M** và **50%C68/50%M** trước khi nhận kết quả. Lần thử này thay đổi tỷ trọng giữa hai đầu ra, giữ nguyên recipe ML/DL nguồn.

## 7. Kết quả nào đã được xác nhận?

| Đầu ra | Private ROC-AUC được người dùng báo | Chênh so với C68 |
|---|---:|---:|
| C68 nguyên bản | 0,94868 | — |
| NB37 75%C68/25%M | 0,94880 | +0,00012 |
| **NB37 50%C68/50%M** | **0,94882** | **+0,00014** |
| M_rebuilt riêng | Chưa có điểm trong hồ sơ | Chưa xác định |

50/50 hơn 75/25 **0,00002** và hơn C61 cũ **0,00021**. Đây là thứ tự các điểm đã báo; chưa xác lập ý nghĩa thống kê hay tỷ lệ tối ưu. Chưa có public score của hai blend trong hồ sơ đã đọc. A/B của workspace là hai mốc riêng, chưa có private tương ứng để khẳng định NB37 vượt chúng.

OOF của **M_rebuilt** đã được kiểm toán trên đủ 699.960 dòng:

| Thành phần của M | OOF ROC-AUC |
|---|---:|
| F01e GLM hỗ trợ | 0,951297 |
| F02e residual XGBoost | 0,951340 |
| F03a standalone XGBoost | 0,951131 |
| F04c RealMLP | 0,950597 |
| F03b EBM | 0,949451 |
| Meta residual decomposition | 0,951767 |
| Meta rank-logit | 0,951769 |
| **Blend hai meta của M** | **0,9517736692** |

M có mean fold AUC **0,9517859782**, logloss **0,0438000824**. Những nhánh có AUC riêng thấp hơn vẫn có thể bổ sung tín hiệu cho ensemble. LOFO trong quy trình meta hiện có ghi nhận mức giảm khi bỏ RealMLP khoảng 47 ppm và EBM khoảng 23 ppm; đây là chẩn đoán nội bộ của M, không phải mức đóng góp private của từng mô hình.

**Không ghi OOF 0,951774 là OOF của champion 50/50.** OOF này là metaCV của M dùng lại global base OOF, chưa fully nested toàn pipeline và chưa trực tiếp kiểm công thức test CV/refit. C68 chưa có vector final OOF tương thích đủ lineage để dựng OOF cho blend ngoài cùng.

## 8. Môi trường, khả năng tái lập và giới hạn

Lần FULL đã nhận hoàn tất trên **Tesla T4**, n_jobs=4, khoảng **3 giờ 49 phút 45 giây**. Đây là thời gian NB37 tái huấn luyện M và xuất blend, chưa gồm chi phí tạo C68 trước đó. Cấu hình hướng dẫn chọn GPU T4x2; source sử dụng một GPU.

Artifact ghi Python 3.13.16, PyTorch 2.11.0+cu130, XGBoost 3.4.1, LightGBM 4.6.0, scikit-learn 1.6.1, pytabkit 1.8.0 và interpret 0.7.8. Đây là phiên bản của lần chạy đã nhận, không phải cam kết cho mọi lần retrain.

Notebook có 51 main units, 81 numeric caches, kiểm SHA dữ liệu/code/môi trường, checkpoint atomic và resume theo manifest. Tất cả 5 CSV đã được đọc lại, kiểm 299.984 ID duy nhất, đúng sample order và xác suất hữu hạn trong [0,1]. Báo cáo 40 ghi kiểm toán 553 kiểm tra và sai số công thức blend tối đa 2,22e-16. Các chi tiết này giúp nhận diện output và tiếp tục công việc; cùng seed/source vẫn có thể không tái tạo nguyên byte khi đổi package, GPU hoặc đường resume.

Các giới hạn cần nêu khi trình bày:

- Điểm private do người dùng cung cấp; workspace không có private labels để tính lại hoặc lập confidence interval cho chênh điểm.
- MetaCV tái sử dụng global base OOF: base predictions của meta-training rows có thể phụ thuộc nhãn meta-held fold. Rà source còn ghi nhận phụ thuộc bên trong TE/early stopping và offset. Chưa có validation outer độc lập đầy đủ cho cả recipe đã submit.
- Các fold/seed và tỷ lệ dữ liệu học của C68/M khác nhau; không trừ trực tiếp hai OOF để kết luận kiến trúc thắng.
- Gain private quan sát được thuộc toàn bộ phép blend hai pipeline. Chưa thể quy cho riêng RealMLP, TabM, EBM hoặc một feature.

NB44 là công việc validation bổ sung về sau. Kết quả partial hiện có mới có C68 outer fold 0, chưa hoàn tất M tương ứng; chưa bổ sung paired validation cho champion.

## 9. Đọc NB37 ở đâu và nhận diện đúng file

NB37 có 11 cell theo JSON, chỉ số bắt đầu từ 0. Cell 2 là cấu hình; cell 4 là import; cell 6 nhúng 14 cell Python của source ML/DL; cell 8 chứa điều phối dữ liệu, cache và blend; cell 10 gọi chạy. Trong source nhúng, các phần quan trọng là:

| Cell nguồn gốc | Nội dung |
|---|---|
| 3–5 | Cấu hình, đọc dữ liệu, folds, schema, integer keys |
| 6–7 | Feature helpers, GLM, target encoding, AUX và group features |
| 9 / 11 / 13 / 15 | F02e cùng GLM / F03a / RealMLP / EBM |
| 17 | Hai meta, phối meta, LOFO |
| 19 | Full refit, phối CV/refit, xuất M |
| 21–22 | Biểu đồ và metrics |

CSV tốt nhất: [submission_c68_50_m50.csv](D:/Antigravity_S6E11/outputs/37_mldl_blend/received_20261208/submission_c68_50_m50.csv).

```text
SHA-256: fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0
```

`submission.csv` mặc định và `submission_c68_original.csv` của NB37 đều là C68 nguyên byte, private 0,94868. Khi dẫn chứng kết quả 0,94882, phải ghi đúng tên file 50/50.

## 10. Đoạn có thể dùng trong báo cáo

> NB37 xây dựng một ensemble cho bài toán phát hiện gian lận giao dịch bằng cách kết hợp hai pipeline có cấu trúc khác nhau. Thành phần C68 là ensemble 8 nhánh sử dụng GLM, CatBoost, LightGBM, XGBoost và residual TabM. Thành phần ML/DL được tái huấn luyện với 10-fold cross-validation, gồm residual XGBoost trên nền GLM, standalone XGBoost, RealMLP và Explainable Boosting Machine. Pipeline khai thác đặc trưng chữ số, tương tác, target encoding có smoothing, tần suất và độ lệch theo ngữ cảnh. Các dự đoán ML/DL được tổng hợp qua residual decomposition và rank-logit stacking, sau đó kết hợp CV với full refit. Đầu ra cuối phối C68 và ML/DL theo tỷ lệ 50/50 trên thang logit, đạt private ROC-AUC 0,94882 theo điểm được người dùng cung cấp, tăng 0,00014 so với C68. OOF khoảng 0,951774 thuộc riêng tầng metaCV của ML/DL; chưa có OOF tương thích để xác nhận toàn bộ blend cuối hoặc chứng minh tỷ lệ 50/50 tối ưu.

Nguồn đối chiếu chính:

- [Kết quả FULL NB37 và kiểm toán output](D:/Antigravity_S6E11/reports/40_NB37_FULL_Results_20261208.txt).
- [Phân tích lại bản tốt nhất](D:/Antigravity_S6E11/reports/64_Best_Version_Reanalysis_20261210.txt).
- [Đối chiếu kiến trúc C68](D:/Antigravity_S6E11/reports/38_Champion94868_MLDL62_Blend_Assessment_20261207.txt).
- [Metrics ML/DL thực nhận](D:/Antigravity_S6E11/outputs/37_mldl_blend/received_20261208/mldl_training_metrics.json).
- [Source ML/DL dạng text](D:/Antigravity_S6E11/outputs/mldl_champion_comparison_20261207/mldl_source.txt:155) và [source C68](D:/Antigravity_S6E11/outputs/champion94868_drive_audit_20261207/improved_source.txt:962).

Lượt tổng hợp này chỉ đọc source/artifact và kiểm lại nhận diện CSV, ID, công thức blend; không chạy lại training, không đổi notebook/CSV gốc, không tạo submission mới hoặc truy cập Kaggle.

Kiểm tra mới ngày 11/12: 51 checks PASS, 0 model fits; NB37 và 14 cell source nhúng khớp SHA; cả 5 CSV khớp SHA/schema/299.984 official IDs/thứ tự/range. Kiểm độc lập bằng odds cho hai blend đạt sai số tối đa 2,220446049250313e-16. Metrics OOF ở trên dẫn từ artifact đã được kiểm toán trước đó, không tính lại OOF trong lượt này. Bằng chứng: [verification.json](D:/Antigravity_S6E11/outputs/69_nb37_explanation_20261211/verification.json).
