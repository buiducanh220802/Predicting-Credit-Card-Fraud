# Từng phiên bản: thay đổi gì, đo được gì, còn thiếu gì?

Mục lục: [V1](#v1) · [V3](#v3) · [V5.1](#v51) · [Cell đọc sâu](#cells) · [Tổng hợp](#summary).

Đọc [bản đồ](00_version_map.md), [dữ liệu](02_data.md) và [mô hình](03_models.md) cùng file này.
OOF là prediction của các dòng được giữ ngoài fit base model; CV là cross-validation;
public LB là điểm trên phần test do Kaggle giữ nhãn. Các số ở đây có thể là metric lịch sử
được lưu, không phải một lần huấn luyện mới.

<a id="v1"></a>
## V1 — xây mốc ba họ dự đoán

### Mục tiêu và thay đổi so với trước

**[Sự thật từ repo]** Frozen V1 là mốc đầu của luồng đã chốt, không có một checkpoint parent
bắt buộc được notebook cuối nạp để train. Source tự đọc CSV và có thể train khi thiếu cache.
(Nguồn: `outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb`, cells2,4,12–16.)
Không có phép so cặp đầy đủ với “bản đầu tiên chỉ raw features” trong luồng canonical;
không đặt một con số gain giả ở điểm xuất phát.

**[Sự thật từ repo]** Bảng thành phần V1 diễn đạt cấu trúc source, không coi đó là từng
cải tiến đã đo độc lập. Nguồn: cùng notebook, cells6–20.

| Thành phần | Trước mốc V1 | V1 đã có |
|---|---|---|
| Feature | Không đủ artifact parent để định lượng | Raw, exact/int/decimal TE, GLM digit TE, frequency, spline MRS |
| Learner | Không khẳng định một baseline đã đo | GLM + LightGBM + XGBoost nhiều seed |
| Hợp nhất | Không có before xác minh | Rank blend cố định, chọn giữa hai recipe từ OOF |

### Dữ liệu và pipeline

**[Sự thật từ repo]** Input có **24** feature, bỏ ID và nhãn khỏi X; outer **5-fold seed42**,
XGB seed **7/42/2026**. GLM dùng OHE/scaling fit trong outer train; TE GLM có cross-fitting;
spline MRS lại được fit trước CV trên train+test X. (Nguồn: V1 cells2,6,10,12,16.)

```mermaid
flowchart TD
    D["CSV chính thức, giữ ID ngoài X"] --> FE["Raw, digit keys, TE/frequency, spline"]
    FE --> G["GLM probability"]
    FE --> L["LightGBM probability"]
    FE --> X["XGB bagging margin"]
    G --> R["Đổi từng vector thành rank percentile"]
    L --> R
    X --> R
    R --> B["Blend và lựa chọn trên OOF"]
    B --> S["CSV test mang score thứ hạng"]
```

### Kết quả và độ ổn định đã ghi

**[Sự thật từ repo]** Bảng dưới lấy từ README và output lưu trong notebook, không chạy lại.
Nguồn: `V1_README_original.md`, §2; V1 notebook cells12,14,16,20,22.

| Thành phần | Pooled OOF AUC |
|---|---:|
| GLM | 0,9504425 |
| LightGBM | 0,9504212 |
| XGBoost ba seed | 0,9504396 |
| Rank blend đã chọn | 0,9508988577 |

**[Sự thật từ repo]** Public **0,95069**; test score mean khoảng **0,500002**, là rank score.
Nguồn: README V1 §2; V1 cells24,26. Các fold ensemble được V3 summary giữ là
**0,9501484 /0,9516951 /0,9556518 /0,9515761 /0,9456177**.
(Nguồn: `research_v3/final_ensemble_summary.json`, `v1_folds`.) Spread giữa folds cho thấy
một pooled score không kể hết độ khác nhau giữa các nhóm validation.

### Hạn chế quan sát được sau mốc V1

| Mức | Hạn chế có bằng chứng | Dấu hiệu/source |
|---|---|---|
| Cao về sử dụng probability | Output được gọi `is_fraud` nhưng là rank score | Mean khoảng0,5 và công thức rank trong cells20,24; không dùng trực tiếp như calibrated fraud probability |
| Vừa về validation | Spline dùng X ngoài outer train | Cell6 fit `spline_transformer` trên `mrs_combined` train+test; không dùng y nên không gọi đây là target leakage, nhưng không strict inductive |
| Cao về cache provenance | Tên in “verified” mạnh hơn kiểm tra thực tế | Cell12 `is_cache_valid` chỉ kiểm length; không SHA/ID/fold/version |
| Vừa về lựa chọn | Chọn blend dựa trên OOF và bootstrap cùng prediction | Cells20,22; CI có điều kiện trên fitted scores, không bao trùm chọn model và retraining |
| Vừa về giải thích kết quả | Output notebook đã lưu là load cache ở các nhánh chính | Streams cells12,14,16; source mô tả train path nhưng log hiện có không chứng minh một fresh scratch run |

### Phiên bản kế tiếp xử lý đến đâu?

**[Sự thật từ repo]** Sources đối ứng: V1 cells6,12,20; V3 cells6–9,17,19;
V3_RESEARCH_STATE/Diagnostics; manifest/summary V3.

| Hạn chế/mục tiêu | Thay đổi V3 | Kết quả sau thay đổi | Mức xác nhận |
|---|---|---|---|
| Muốn biểu diễn risk tail/digit tốt hơn | Dual splines, key recovery, A3/A4 bagging | GLM tốt nhất ghi từ V1 **0,9504425** tới A4 **0,9506289** | Tổng thể cấu hình; chưa cô lập từng thay đổi |
| Feature fit chưa hoàn toàn theo fold | Spline/scaler/TE fit trong GLM fit_rows | Code scope thay đổi rõ | Xử lý phần spline; không tự giải quyết selection/meta dependence |
| Rank score chưa probability | Standardized-logit simplex + Platt | V3 test mean khoảng **0,016599** | Đổi thang output có thật; mean gần prior chưa chứng minh calibration mọi phân khúc |
| Muốn thêm các lỗi bổ sung | Cây offset và CatBoost, học bộ trộn | Ensemble **0,95089886→0,95107708**, tăng **0,00017822**, 5/5 fold dương theo summary | Legacy paired development; chưa là independent whole-pipeline test |
| Cache thiếu dấu vân tay | Manifest SHA cho bank gốc | Đã đối chiếu **21** artifact trong audit lineage | Xác minh bank được cung cấp, không bảo đảm mọi cache tùy ý |

**[Kiến thức nền]** Bài học: score xếp hạng tốt không đồng nghĩa probability tốt; kiểm helper
phải được đọc đúng scope. **[Suy luận]** V1 là một mốc có ích để biết tín hiệu nào vẫn chưa
được giải thích, thay vì bắt đầu từ việc tăng độ sâu hoặc thêm model vô hạn.

<a id="v3"></a>
## V3 research — mở rộng biểu diễn và học cách phối

### Mục tiêu và trước/sau

**[Sự thật từ repo]** V3 dùng V1 làm đối chứng phương pháp, nhưng predictor cuối không cần
V1 predictions để train/infer; các đường V1 là diagnostic tùy chọn. V3 được phát hành dưới
nhãn V2 và có cùng CSV nguyên byte. (Nguồn: V3 cells2,17,21; luồng chuẩn §§1,3,5.)

**[Sự thật từ repo]** Nguồn bảng: V1 cells6,12–20; V3 cells6,9,11,13,15,17,19.

| Thành phần | V1 | V3 |
|---|---|---|
| GLM | Một recipe chính | A3 nền +A4 digit/tương tác; multi-seed |
| Cây | LGB +XGB nông | LGB/XGB/Cat standalone và residual |
| Offset | Không nằm trong ba nhánh | GLM margin train được tạo trong inner CV |
| Tree features | 60 cột | 69 cột |
| Blend | Rank weights cố định | Simplex trên logits chuẩn hóa; chọn rule từ OOF |
| Output | Rank score | Logistic-calibrated probability |

### Dữ liệu, đặc trưng và pipeline

**[Sự thật từ repo]** Dùng cùng CSV và outer5 seed42. A3/A4 có exact/đa độ phân giải TE,
OHE/spline/frequency/group-relative; cây nhận raw cùng TE và frequency. B5 là subset ba seed
của B6, không phải fit thêm một thuật toán độc lập. (Nguồn: V3 cells4,6,9,11.)

```mermaid
flowchart TD
    D["Raw CSV"] --> K["Key bank và feature theo fit scope"]
    K --> G["A3/A4 GLM"]
    G --> M["Nested GLM train margins"]
    K --> ST["B2/B3/C0/D1 standalone"]
    K --> R["B6/C2/D2 residual"]
    M --> R
    R --> B5["B5 dùng lại subset B6"]
    G --> BANK["Bank OOF và test CV"]
    ST --> BANK
    R --> BANK
    B5 --> BANK
    BANK --> META["So rule ensemble, simplex, calibration"]
    META --> S["submission_v3.csv"]
```

### Kết quả measured và các thử nghiệm không được giữ

**[Sự thật từ repo]** OOF legacy cuối **0,9510770826396684**, public **0,95092**. Meta-split
seed7 trên cùng bank cho **0,9510789930956591**; không phải retrain base models ở một split
outer độc lập. Bootstrap được lưu với CI **[0,00004414;0,00031557]**, p=**0,008** cho delta
vs V1; CI này có điều kiện trên prediction đã fit và quy trình lựa chọn lịch sử. (Nguồn:
`final_ensemble_summary.json`, `final_oof_auc`, `seed7_nested_auc`, `bootstrap_1000`;
V3 notebook cell17; README V3 §2.)

**[Sự thật từ repo]** Những lựa chọn V3 không đều tốt hơn: A1 **0,9504560** → A2 nhiều
feature **0,9504059**; LGB B2 **0,9506693** so B4 sâu hơn **0,9503099**; XGB C0
**0,9505244** so C1 **0,9504216**. Đây là thử nghiệm theo cấu hình, không cô lập một tham số
trong mọi cặp. (Nguồn: `_evidence/full/facts.json`, `V3_summary.all_candidates`, đọc từ
`research_v3/final_ensemble_summary.json`; `V3_RESEARCH_STATE_original.md`, Tracks A–D.)

![AUC theo fold của V1 và V3](figures/04_v1_v3_folds.png)

**[Sự thật từ repo]** Hình dùng các fold AUC đã lưu trong summary V3, không tính AUC mới;
script [make_figures.py](figures/make_figures.py) tái tạo hình. Các fold được giữ cùng vị trí
để so legacy V1/V3; sự chênh giữa fold không phải error bar chuẩn của mean.

### Hạn chế quan sát được sau V3

| Mức | Bằng chứng | Điều được và chưa được kết luận |
|---|---|---|
| Cao về whole-pipeline validation | Cell17 chọn max của các ensemble rules, LOO và secondary meta split trên bank cố định | Có bước học/selection; tên “strict nested” không xóa phụ thuộc qua base OOF |
| Vừa về dữ liệu fit cuối | B6/C2/D1/D2 source dựng outer features rồi dùng phần 90% để fit/ES | Test CV nhận ensemble của các mô hình tập con; full refit là một policy khác cần kiểm |
| Vừa về independence | Correlation OOF rất cao; B5/B6 chung seed, A3 đi vào offsets | Nhiều cột không tương đương nhiều nguồn lỗi độc lập |
| Cao về export scratch | Cell21 chỉ xuất submission; không có NumPy save bank/manifest trong notebook phát hành | Không tự nối được scratch output sang input V5.1 nếu thiếu bước export |
| Vừa về calibration metric | Calibrator được fit trên score OOF/y rồi dùng chính cặp đó cho một số diagnostics | Logloss sau calibration chưa fully out-of-sample cho calibration stage |

**[Sự thật từ repo]** Sources cho bảng: V3 cells7,9,11,13,15,17,19,21;
`lineage_audit.json`, `dependency_findings`; correlation recomputed trong `facts.json`.

### V5.1 nhắm vào hạn chế nào?

| Hạn chế/mục tiêu | Thay đổi V5.1 | Before/after có bằng chứng | Xử lý đến đâu? |
|---|---|---|---|
| Fit cuối chỉ dùng tập con | Refit base models trên full train | Public **0,95092→0,95123**, delta **+0,00031** | Có public gain; chưa có OOF/private cặp tương ứng xác nhận policy |
| ES bỏ thêm dữ liệu fit | Pilot median×1,10, khóa rounds, fit all train | Có rounds metadata và shape full train | Xử lý việc bỏ ES holdout ở fit cuối; không chứng minh hệ số1,10 tối ưu |
| Giữ baseline architecture | Giữ OOF V3, thay test prediction | Rank corr test V3/V5.1 **0,9993963263** | Thay test có thật; corr không thay AUC |
| Meta/selection/export limits | V5.1 cần bank sẵn, cùng recipe meta | Không có experiment độc lập sửa toàn bộ các giới hạn này | Chưa giải quyết |

**[Sự thật từ repo]** Sources: V5.1 cells11–12; `V5.1.zip::s6e11_v5/full/refit/refit.json`;
V6 notebook cell0 cho public; `outputs/v51_model_analysis_20261212/audit.json` cho correlation.
**[Kiến thức nền]** Bài học: tối ưu thành viên và tối ưu ensemble là hai nhiệm vụ; lựa chọn
trên cùng OOF cần được công khai. **[Suy luận]** Giữ architecture để thử một policy refit
giúp giới hạn phạm vi thay đổi, nhưng số dòng và số vòng vẫn thay đổi cùng nhau.

<a id="v51"></a>
## V5.1 — full refit của hệ V3

### Mục tiêu và bảng thay đổi

**[Sự thật từ repo]** TASK='refit' gọi full_refit rồi return; không chạy các branch external,
ranking, EBM/ExtraTrees chỉ vì tên chúng có trong dispatcher dùng chung. (Nguồn:
`references/V5_01_Full_Refit.ipynb`, cells3,14,15.)

| Thành phần | V3 CV | V5.1 |
|---|---|---|
| Training fit cuối | Outer train hoặc phần fit sau ES | Toàn train |
| Rounds | Fixed hoặc chọn bằng ES theo nhánh | B2/B3 fixed; các nhánh khác dùng pilot |
| Train margins | Nested trong outer train | Cross-fit toàn train trước fit cây cuối |
| Meta training | OOF V3 | Giữ OOF V3 |
| Meta input test | Test CV của thành viên | Test prediction từ full refit |
| Calibration | Score OOF V3/y | Cùng nguồn OOF V3/y |

**[Sự thật từ repo]** Nguồn bảng: V3 cells9–19; V5.1 cells5,10–12.

### Pipeline, input và prediction cuối

**[Sự thật từ repo]** Input bắt buộc là CSV + `research_v3.zip`/thư mục manifest.
Bank có **20** NPY và **1** NPZ margins trong manifest; V5.1 dùng full train **699.960** dòng,
test **299.984**. (Nguồn: `v3_manifest_original.json`; ZIP `refit.json`; V5.1 cell5.)

```mermaid
flowchart TD
    B["V3 bank OOF/test và clean margins"] --> M["Học bộ trộn từ OOF V3"]
    B --> P["Pilot rounds trên train"]
    D["Raw train/test"] --> P
    D --> O["Train margin ngoài mẫu, test margin full"]
    P --> F["Full fit GLM/cây với rounds đã khóa"]
    O --> F
    F --> T["Trung bình seed: vector test mới"]
    T --> S["Chuẩn hóa, phối score, calibration"]
    M --> S
    S --> CSV["Kiểm ID và xuất CSV"]
```

**[Sự thật từ repo]** Số vòng thực: B2 **2800**, B3 **2200**, C0 **2543**, B6/B5 **376**,
C2 **844**, D1 **3611**, D2 **1178**. Seed chính **7/42/101/777/2026**; B5/D1 chỉ
**7/42/2026**. (Nguồn: V5.1 cells3,10,12; ZIP `rounds_full.json`, `refit.json`.)
GLM fit không có “số cây”; max_iter là giới hạn optimizer riêng.

**[Sự thật từ repo]** B2/B3 trung bình probability trước rồi logit; các nhánh khác trung bình
margin. Công thức meta fold là `s_f=Σw_fj(z_j−μ_fj)/sd_fj`, test là mean các s_f, cuối cùng
logistic calibration. V5.1 không dùng full-model train prediction để giả tạo OOF.
(Nguồn: V5.1 cells5,12.)

**[Sự thật từ repo]** ID test **699960** có probability V5.1 **0,0001787495581685**.
Đây là giá trị đọc từ CSV FULL đã lưu, không được tính từ feature smoke mẫu.
(Nguồn: `kaggle_inputs/v51_refit_test.csv`, dòng ID tương ứng;
`outputs/v51_model_analysis_20261212/audit.json`, `first_test_row_saved_full_predictions`.)

### Kết quả và độ ổn định

**[Sự thật từ repo]** Public tăng từ **0,95092** lên **0,95123**, nhưng không có OOF riêng
của V5.1 refit policy. Mean probability test **0,01666263**, Spearman với V3 **0,99939633**,
MAE probability **0,0005759041**, maxdiff **0,1207970738**. (Nguồn: V6 notebook cell0;
`outputs/v51_model_analysis_20261212/audit.json`, `test_only_diagnostics_not_auc`.)
Thay đổi trung bình nhỏ vẫn có những dòng đổi mạnh; không có nhãn test để nói dòng nào đúng.

**[Sự thật từ repo]** Pilot C2 chọn **74–1284** vòng, D2 **31–1553**; full refit dùng median
nhân **1,10**. (Nguồn: `V5.1.zip::s6e11_v5/full/refit/rounds_5fold.csv` và cell12.)
Đây là độ nhạy quan sát được, chưa chứng minh nguyên nhân chênh public/private.

### Hạn chế hiện còn và bước tiếp theo

| Mức | Hạn chế | Bằng chứng | Bước tiếp có căn cứ |
|---|---|---|---|
| Cao | Chưa có xác nhận policy full refit ngoài public | Cell12 không tạo OOF riêng; artifact chỉ có test/metadata | Đánh giá policy trong outer validation giữ toàn pipeline bên trong outer train |
| Cao | Phụ thuộc bank gốc và mapping | Input manifest/margins trong cell5; arrays không chứa đầy đủ provenance theo ID ở mỗi vector | Export ID/fold/package cùng bank và kiểm checksum trước replay |
| Vừa | Chuyển meta/calibration từ CV models sang full models | `changed` giữ bank OOF và thay test | Kiểm distribution/calibration trên validation của policy phù hợp |
| Vừa | Số vòng pilot biến động và multiplier heuristic | CSV pilot/cell12 | Chỉ so một policy rounds mới nếu có giả thuyết/validation đăng ký trước |
| Vừa | Dễ phóng đại ý nghĩa nhiều thành viên | B5 subset B6; common offset/TE | Ablation đúng fold, đo chi phí và độ ổn định, không chỉ nhìn weights |

**[Sự thật từ repo]** Chưa có “V5.1 kế tiếp đã sửa hết” trong luồng chính. Các screen V5.2–V5.6
không tự trở thành phiên bản tốt hơn; xem [hạn chế và thử nghiệm thất bại](05_limitations_and_future.md).
**[Kiến thức nền]** Bài học: final fit trên đủ train là một lựa chọn production hợp lý để thử,
nhưng CV của architecture gốc không tự đánh giá lựa chọn ấy. **[Suy luận]** Khi giải thích
V5.1, nên nhấn mạnh policy thay đổi và bằng chứng public, tránh gọi full refit là gain chắc chắn.

<a id="cells"></a>
## Đọc từng cell theo đúng vai trò

**[Sự thật từ repo]** Dưới đây là index JSON từ 0; khối markdown không được tính thành một
fit. Nguồn: notebook gốc tương ứng; [_evidence/full/cell_reading_index.json](_evidence/full/cell_reading_index.json).

| Bản | Cells code theo nhiệm vụ |
|---|---|
| V1 | 2 config/device; 4 đọc CSV/guard; 6 keys/spline; 8 encoder checks; 10 fold; 12 GLM/cache; 14 LGB; 16 XGB; 18 correlation; 20 blend/bootstrap; 22 select; 24 test rank; 26 export |
| V3 | 2 config/path/device; 4 data/fold; 6 keys/encoder; 7 bank/register; 9 GLM/margins; 11 LGB/design; 13 XGB; 15 Cat; 17 meta/selection/diagnostics; 19 calibration/figures; 21 CSV export |
| V5.1 | 3 config; 5 data/bank/meta/calibration/CSV helpers; 7 keys/tree design; 8 GLM features/fit; 10 margin/tree adapters; 11 baseline/pilot; 12 full refit; 14 variant labels; 15 dispatcher; 17 entry point |

<a id="summary"></a>
## Tổng hợp xuyên suốt

**[Sự thật từ repo]** Nguồn bảng: README V1/V3 §2; manifest V3; V5.1 cell12/refit.json;
V6 notebook cell0. Các số CV không dùng để dựng một điểm OOF V5.1 giả.

| Phiên bản | CV legacy | Public đã ghi | Thành viên đầu ra | Feature/cách phối | Giới hạn chính còn lại |
|---|---:|---:|---:|---|---|
| V1 | 0,95089886 | 0,95069 | 3 | TE/digit/spline, rank blend | Cache chỉ length; spline transductive; selection từ OOF |
| V3 research/release V2 | 0,95107708 | 0,95092 | 10 | Feature mở rộng, offset, simplex/calibration | Meta/selection dependence; fit CV dùng tập con |
| V5.1 | Không có riêng | 0,95123 | 10, gồm B5 subset | Giữ architecture, test full refit, meta từ OOF V3 | Thiếu validation policy; chuyển thang CV→full; provenance bank |

Tiếp tục [hạn chế và hướng sau](05_limitations_and_future.md), hoặc tập nói với
[presentation kit](06_presentation_kit.md).
