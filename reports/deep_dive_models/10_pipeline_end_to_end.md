# 10. Pipeline từ giao dịch đến dự đoán cuối

**[Từ repo]** Luồng chuẩn là V1 → V3 research (=release V2) → V5.1 full refit. V1 là nền phương pháp/đối chứng, không là pretrained input bắt buộc của V3; V4 là các nhánh thử, không là một tầng bắt buộc tới V5.1. Nguồn: Canonical_Flow §2–7; V3 cell 18 dòng 144–159; V51 cell 6 `base_frozen`, cell 13.

Mục lục: [Quy ước shape](#shape) · [V1](#v1) · [V3](#v3) · [V5.1](#v51) · [Một ID thật](#trace) · [OOF và leakage](#oof) · [So sánh](#compare) · [Khi thuyết trình](#presentation). [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [tự kiểm tra](20_self_test.md).

<a id="shape"></a>
## Quy ước shape và nguồn dữ liệu

**[Từ repo]** Shape là số hàng×số cột. Raw train có 699.960 dòng và24 feature, kèm nhãn tách riêng; raw test 299.984 ×24. ID không đưa làm raw feature. Nguồn: V1 cell 5/7; V3 cell 5; V51 cell 6 `set_data`. Năm outer folds cùng StratifiedKFold(shuffle=True, seed 42).

**[Kiến thức nền]** Một design matrix có d_f cột khi encoder fit ở fold f; d_f có thể phụ thuộc category hiện diện. Metadata lịch sử GLM A3/A4 ghi209/248 cột, nhưng không biến hai số này thành lời hứa shape cho mọi fold hoặc môi trường. Trong sơ đồ dùng d3_f, d4_f; cây V1 có 60 cột theo code raw24+TE36, cây V3/V5.1 có 69 cột raw24+TE/frequency/relative45.

**[Từ repo]** Các kích thước outer/early-stop ở các fit có 90/10 được tính từ source split, không chạy train: outer train=559968, validation=139992; inner held đầu của10-fold có 55997 dòng, fit=503971. Nguồn: V3 cell 12 dòng 111–115, cell 16 dòng 27–35; V1 cell 17 dòng 58–61. Những fit dùng inner stopping chỉ fit khoảng72% toàn train; B2/B3 và C0 được refit outer train. Các full fits V5.1 dùng 699.960 dòng.

<a id="v1"></a>
## V1: ba họ và rank blend

**[Từ repo]** Các hộp “apply” trong sơ đồ nhận validation/test qua đúng transform đã fit, không fit nhãn apply. Ngoại lệ scope không nhãn: spline V1 fit merchant risk của train+test trước CV. Nguồn: V1 cell 7 dòng 74–79; cell 13/15/17/21/25.

```mermaid
flowchart TD
    R["Raw train 699960×24 + y699960; test299984×24"] --> S["5fold seed42; tr559968,va139992"]
    S --> G["GLM fit559968×d_f; spline V1 từ train+test"]
    S --> L["LGB fit559968×60; depth2,4leaves"]
    S --> X["XGB fit503971×60;3seeds;3000rounds"]
    G --> V["OOF699960×3; test299984×3; p,p,margin"]
    L --> V
    X --> V
    V --> K["Rank699960×3;test rank299984×3"]
    K --> C["Selector:1rule từ OOF699960×3 và y"]
    C --> T["Test score299984×1;rank45/35/20 hoặc50/50"]
    T --> CSV["CSV299984×2:id,is_fraud"]
```

**[Từ repo]** XGB V1 không dùng 10% bị bỏ làm eval_set; không gọi đây là early stopping V1. Averaging seed/fold xảy ra trên margin XGB, probability GLM/LGB, rồi rank từng vector. CSV rank score không phải probability fraud. Nguồn: V1 cell 17 dòng 58–86; cell 25.

**[Từ repo]** Hàm `is_cache_valid` của V1 chỉ kiểm tồn tại/đọc được và độ dài OOF/test; không kiểm ID, fold hoặc hash của array. Vì vậy chữ “verified” trong thông báo cache không tự chứng minh model đã train lại từ source notebook trong một run được lưu. Source V1 cell 13 dòng 13–27; không hứa scratch tái tạo prediction nguyên byte, nhất là TargetEncoder chưa khóa random_state.

<a id="v3"></a>
## V3: OOF mười cột, simplex và Platt

**[Từ repo]** A3/A4 và B2/B3 fit cả outer train. Các nhánh offset dùng clean margin ngoài mẫu cho train; C0 chọn vòng trong inner split rồi refit outer train. Các residual/D1 fit có inner early stopping. Nguồn: V3 cells10/12/14/16.

```mermaid
flowchart TD
    R["Raw train699960×24+y;test299984×24"] --> F["5fold42;tr559968;va139992"]
    F --> G["A3/A4 design559968×d3_f,d4_f;5seeds"]
    G --> M["Clean margin:tr559968×1;va139992×1;test299984×1;inner5fold"]
    F --> D["Tree design999944×69;fit statistics chỉ từtr"]
    D --> B["B2/B3:fit559968×69;out va139992×2"]
    D --> C["C0/C2:out va139992×2;5seeds"]
    D --> H["B5/B6,D1/D2:out va139992×4;3/5seeds"]
    M --> C
    M --> H
    G --> O["OOF699960×10;CV test299984×10"]
    B --> O
    C --> O
    H --> O
    O --> E["Mỗi meta fold:train559968×10;va139992×10;μ,σ,w mỗi10"]
    E --> Q["Score OOF699960×1;test mean299984×1"]
    Q --> P["Platt fit699960×1+y;2coefficients"]
    P --> CSV["Probability test299984×1;CSV299984×2"]
```

**[Từ repo]** Tree builder dựng dataframe cho cả train+test để truy cập apply rows, nhưng các bảng nhãn/statistics được fit từ fit_rows. Việc dataframe có 999.944 hàng không nghĩa tất cả rows/labels đều được dùng model.fit. B2/B3 xuất probability; tám cột còn lại là margin trước meta. Nguồn: V3 cell 12 dòng 9–59; cell 8; cell 18.

**[Từ repo]** Bank cần cho V5.1 gồm 20 NPY OOF/test và1 NPZ clean margins, kèm manifest. Notebook V3 phát hành có thể train scratch nhưng không tự xuất đầy đủ bank/manifest này; cần bước export riêng nếu tạo bank mới. Không hứa chạy nguyên hai notebook liên tiếp là đủ tái tạo input contract. Nguồn: Canonical_Flow §7; V3 cell 8/22; V51 cell 6.

<a id="v51"></a>
## V5.1: full refit không tạo OOF mới

**[Từ repo]** Nguồn: V51 cell 11 `margin/tree`, cell 12 `round_pilots`, cell 13 `full_refit`. Số seed/cột giữ recipe V3; B5 lấy ba trong năm B6. A3 train offset dùng inner5 fold×2 seeds, còn test margin là mean các GLM full fit.

```mermaid
flowchart TD
    R["Raw train699960×24+y;test299984×24"] --> P["5pilots:fit559968×69;valid139992×69;5model roundcounts"]
    BANK["Frozen V3 OOF699960×10;testref299984×10;15margin arrays"] --> P
    P --> ROUND["Rounds5scalars:C0 2543,B6 376,C2 844,D1 3611,D2 1178"]
    R --> G["Full GLM699960×d3,d4;test299984×2"]
    R --> M["Train GLM offset699960×1:innerOOF;test299984×1:full fits"]
    R --> T["Full tree design999944×69;model.fit699960×69"]
    M --> T
    ROUND --> T
    G --> TEST["Seed average full-test299984×10"]
    T --> TEST
    BANK --> META["Meta fit từ OOF699960×10;5bộμ,σ,w;Platt2coefficients"]
    TEST --> APPLY["Apply meta;score299984×1"]
    META --> APPLY
    APPLY --> FINAL["Sigmoid probability299984×1;CSV299984×2"]
```

**[Từ repo]** Code `changed={m:(bank[m][0],mean(pred[m]))...}` giữ OOF cũ và thay test. Vì thế con số0.9510770826396684 vẫn là baseline OOF V3, không là OOF policy full refit hoặc OOF blend B. Nguồn: V51 cell 13 dòng 23–24; Canonical_Flow §9.

<a id="trace"></a>
## Theo một ID test thật xuyên suốt

**[Từ repo]** Chọn id=699960, vị trí0 trong sample_submission/test order. Các trường raw cần để minh họa model:

| Feature raw | Giá trị thật |
| --- | --- |
| amount_usd | 28.210000 |
| merchant_risk_score | 22.100000 |
| velocity_score | 15.400000 |
| cvv_retry_count | 0 |
| auth_method | OTP |
| merchant_category | Fuel |
| used_vpn | False |
| is_foreign_transaction | False |

**[Từ repo]** Amount28.21 có cents2821, integer28, decimal_cents21; code keybank làm các khóa nhiều độ phân giải rồi factorize. Số category code toàn cục, TE table, scaler, knots và β của từng full/fold model không có đủ dạng serialized trong gói này để suy ra mọi feature số của riêng dòng từ raw. Không đặt số TE hoặc coefficient giả cho ID thật. Nguồn: V3 cell 7; V51 cell 8/9; `real_examples.json`.

**[Từ repo]** Những điểm thành viên **đã lưu thực sự** cho cùng ID:

| Member | Thang raw | V3 raw | V3 margin | V5.1 margin |
| --- | --- | --- | --- | --- |
| A3 | margin | -8.715864 | -8.715864 | -8.716444 |
| A4 | margin | -8.777843 | -8.777843 | -8.820457 |
| B2 | probability | 0.000240 | -8.333844 | -8.379157 |
| B3 | probability | 0.000241 | -8.332242 | -8.347369 |
| B5 | margin | -8.716406 | -8.716406 | -8.653050 |
| B6 | margin | -8.744923 | -8.744923 | -8.658931 |
| C0 | margin | -8.286157 | -8.286157 | -8.309951 |
| C2 | margin | -8.726750 | -8.726750 | -8.683348 |
| D1 | margin | -8.718214 | -8.718214 | -8.645342 |
| D2 | margin | -8.734756 | -8.734756 | -8.706449 |

**[Từ repo]** B2/B3 cột raw ở thang probability; margin được tính bằng logit với clip1e-6 đúng source. V3 lấy từ test vectors frozen bank; V5.1 dựng lại average từng seed từ NPZ, B5 lấy đúng seed 7/42/2026 của B6; A3 lấy cache margin full699960/299984. Chỉ đọc và tính average, không fit model. Nguồn: [read_real_examples.py](labs/read_real_examples.py), [CSV thành viên](evidence/full_course/smoke_test_member_trace.csv), V51 cell 13.

| Phiên bản | [Từ repo] Đầu ra final thật của cùng ID | Truy vết được đến đâu? |
| --- | --- | --- |
| V1 | 0.15458224438636728 rank score | Raw→khóa/recipe thấy trong code; thiếu vector test GLM/LGB/XGB và serialized transforms nên không tái dựng số từng thành phần. Final lấy từ CSV gốc. |
| V3 | 0.00017566421236538517 probability | Có10 raw scores; thiếu đủ bộμ, σ, w từng meta fold nên không tính độc lập mọi trung gian. Final lấy từ CSV gốc. |
| V5.1 | 0.00017874955816854528 probability | Có10 full-refit scores; thiếu metadata meta/calibration riêng được lưu trong ZIP nên không giả khẳng định tái dựng final từng phép nhân. Final lấy CSV pin. |

**[Từ repo]** Với hệ số Platt V3 đã ghi, có thể suy ngược bằng đại số `u=(logit(p)-b)/a` ra-0.969820. Đây là số **suy ngược từ final probability**, không là một intermediate được quan sát độc lập hoặc kiểm lại từ per-fold weights. Không dùng phép suy ngược này làm bằng chứng tái tạo end-to-end. V1 rank score và V3/V5.1 probability khác đơn vị nên không so độ lớn như cùng thang.

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Muốn thấy từng phép nhân đến final trên số đầy đủ, theo dòng 0 của bảng P8 ×3 ở bài 07 → logit/standardize/w ở bài 08 → Platt ở bài 09. Các bảng ấy có đủ input/gradient/output và chạy bằng code; chúng minh họa cơ chế thu nhỏ, không thay vào những ô thiếu artifact của ID thật.

<a id="oof"></a>
## Tạo OOF từng bước và scope leakage

**[Kiến thức nền]** Với năm folds, một lần lặp chọn fold f làm validation; fit mọi thành phần học từ y/x đúng protocol trên bốn folds còn lại. Trong phần train ấy, tạo inner-cross-fit TE; để tạo offset train, còn phải fit GLM và toàn bộ representation trong từng inner train. Dự đoán outer validation rồi gán về đúng vị trí ID. Sau năm lần, mỗi train row có một prediction ngoài phần fit chứa nó; test lấy mean các fit outer.

**[Từ repo]** V3 lưu OOF thành NPY theo row order, không có ID kèm từng phần tử. Lab đọc ID/label chính thức để ánh xạ tám dòng fixture và kiểm nhãn, rồi lấy đúng vị trí; không suy vị trí từ assumption ID luôn bằng index. Tám dòng ví dụ thật (chọn 4 fraud/4 non-fraud để đọc, **không dùng để chọn winner hoặc tính AUC**):

| ID | y | A3 margin | A4 margin | B2 probability | C2 margin |
| --- | --- | --- | --- | --- | --- |
| 328 | 0.000000 | -4.518827 | -4.585166 | 0.016009 | -4.478837 |
| 467 | 0.000000 | -6.389109 | -6.397471 | 0.001655 | -6.369553 |
| 623 | 0.000000 | -5.694905 | -5.628304 | 0.003447 | -5.683985 |
| 956 | 0.000000 | -7.573206 | -7.665031 | 0.000594 | -7.595562 |
| 2004 | 1.000000 | -1.280861 | -1.139666 | 0.242563 | -1.182691 |
| 5183 | 1.000000 | -1.542084 | -1.458530 | 0.163154 | -1.527945 |
| 20357 | 1.000000 | 0.391182 | 0.097917 | 0.542139 | 0.238740 |
| 26405 | 1.000000 | 4.599177 | 4.622122 | 0.987267 | 4.572538 |

**[Từ repo]** Full10 cột ở [smoke_oof_8 rows.csv](evidence/full_course/smoke_oof_8rows.csv); A3/A4/C2 là margin, B2 là probability. Nguồn: checkpoint SHA manifest; smoke_inputs/train.csv; data/train.csv ID/nhãn phục vụ đối chiếu. Không tự diễn giải từng prediction thành đóng góp nhân quả của feature.

**[Kiến thức nền]** Vì sao không dùng prediction train thường? Một model fit trên dòng i có thể mang thông tin y_i vào score của i; meta học từ score ấy gặp mức tự tin không có khi apply. OOF giảm vấn đề trực tiếp này ở base. Tuy nhiên muốn đánh giá toàn pipeline, còn phải xét các phụ thuộc chéo giữa bank rows và scope của selector/calibration.

| Scope | Dữ liệu được phép | Điểm dễ nhầm |
| --- | --- | --- |
| [Từ repo] Base OOF row ởfold0 | Base fit không chứafold0; encoder học nhãn cũng không dùngfold0. | Đúng với việc chấm base trênfold0, không tự xác nhận toàn stack. |
| [Từ repo] Meta train trên rowsfold1–4 | OOF của các rows này đã được tạo bởi base fit trừ fold riêng của row. | Những base fits ấy có thể đã thấy nhãnfold0, tức meta-validation. |
| [Từ repo] Platt trên toàn OOF | Nhận y của tất cả rows khi fit mapping. | Logloss chấm lại các rows ấy chưa là heldout calibration. |
| [Từ repo] Method/hyperparameter/member choice | Cùng bank/folds đã dùng nhiều lượt thử. | Validation score của winner có selection uncertainty chưa được bao phủ đầy đủ bởi bootstrap fixed predictions. |

**[Kiến thức nền]** Ví dụ logic: row r thuộcfold1 có OOF do base fit cácfold0, 2, 3, 4. Khi row r làm meta-train để chấm fold0, cột của r đã phụ thuộc nhãnfold0 qua base fit. Không phải y_r tự lọt vào OOF_r, nhưng pipeline đánh giá meta chưa tách toàn bộ nhãn validation. Nguồn code của cấu trúc này: V3 cell 10/12/14/16 tạo bank theo CV_SPLITS, cell 18 chia lại bank.

**[Kiến thức nền]** Protocol nghiêm ngặt hơn: giữ outer validation ngoài cùng; trong outer train dựng lại TE, base OOF, margin, selection, meta và calibration theo các split nội bộ; fit base cuối trên outer train; chỉ apply outer validation một lần để đo. Không lấy score test/full refit để tự bịa OOF. Giáo trình không mở thí nghiệm này.

**[Từ repo]** Seeds V3 thay TE permutation/sampling và được average; outer seed 42 giữ split đối chứng. Meta diagnostic seed 7 chỉ chia lại meta bank, chưa tạo base bank mới. Nguồn: V3 cell 3, 10, 12, 18 dòng 107–112. Không lặp thử inner3-vs5 của V7.3 để giải thích các điểm số này.

<a id="compare"></a>
## So sánh ba phiên bản và ý nghĩa kết quả

| Mục | V1 | V3 research | V5.1 full refit |
| --- | --- | --- | --- |
| [Từ repo] Base | GLM, LGB, XGB | A3, A4, B2, B3, B5, B6, C0, C2, D1, D2 | Giữ đúng10 cột V3 |
| [Từ repo] Ai đưa input cho ai | Transform→base→rank blend | GLM→offset trees; 10 score→simplex→Platt | Full base test→meta từ OOF V3→Platt |
| [Từ repo] Khác biệt chính | Ba họ, weights cố định | Representation/seed/offset/members/meta đều đổi | Scope fit 100% và rounds policy đổi |
| [Từ repo] OOF lịch sử | .9508988577291527 | .9510770826396684 | ⚠️ KHÔNG TÌM THẤY OOF riêng của policy |
| [Từ repo] Public được nguồn ghi | .95069 | .95092 | .95123 |

**[Từ repo]** Nguồn điểm: Canonical_Flow §9; final_ensemble_summary. Không tính mới AUC từ tám dòng minh họa. V1→V3 OOF tăng0.00017822491051566747 trong lịch sử, nhưng đổi nhiều yếu tố nên chưa quy toàn bộ gain cho một cơ chế riêng. V3→V5.1 public được ghi tăng0.00031; không có OOF policy và nhãn test để xác nhận nguyên nhân hoặc kết quả private.

**[Suy luận]** Giải thích hợp lý là representation giúp base học các pattern khác, offset giúp cây tập trung phần cần sửa, averaging/constraints hãm một phần biến thiên, full refit tận dụng thêm dòng. Đây là các lý do có thể có; chỉ controlled ablation phù hợp mới định lượng từng lý do. B5 trùng seed B6 và các nhánh dùng chung GLM khiến “10 model độc lập” là mô tả sai.

<a id="presentation"></a>
## Bốn câu nói có thể dùng khi thuyết trình

- **[Từ repo]** “V1 là tiền thân phương pháp; V3 final không cần nạp predictor V1.”
- **[Từ repo]** “V3 có 10 cột, nhưng B5 là subset seed B6 và GLM còn cấp offset.”
- **[Từ repo]** “V5.1 giữ OOF V3 cho meta và thay test vectors bằng full refit; tôi không gọi điểm OOF V3 là điểm policy V5.1.”
- **[Kiến thức nền]** “OOF base, meta validation và kiểm định toàn pipeline là ba scope phải giải thích riêng.”

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: mỗi mũi tên có một tập rows được phép học, một thang score và một shape; hiểu ba điều đó giúp trả lời đa số câu hỏi vặn.
