# 06. Target encoding, spline và phạm vi học nhãn

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13) · [14. Đầu vào chính xác và phạm vi nhãn](#s14) · [15. Mô phỏng trọn một lần chạy](#s15).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Encoder và spline biến giá trị giao dịch thành những cột mà logistic hoặc cây dễ học, còn cross-fitting ngăn cột học nhãn của chính dòng cần dự đoán.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Giá trị category không có độ lớn số tự nhiên; một số liên tục có thể mang pattern ở phần nguyên, thập phân hoặc vùng giá trị. Mã số category tùy tiện không nói được rủi ro. TE tóm tắt rủi ro của nhóm; spline cung cấp những đường cơ sở mềm. Chúng giải quyết representation, không tự quyết định AUC của predictor cuối.

**[Từ repo]** V3 GLM dùng exact/digit/interactions TE; cây dùng int/decimal/exact/lead2 TE và các feature không nhãn. Nguồn: V3 cell 10 dòng 58–130; cell 12 dòng 9–59.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** TE giống đọc hồ sơ của những giao dịch khác trong cùng nhóm để đưa ra nhận xét về giao dịch hiện tại. Nếu nhìn luôn kết quả của chính hồ sơ đang chấm thì bài kiểm tra đã bị lộ đáp án. Smoothing giống hỏi ý kiến tỷ lệ chung khi hồ sơ nhóm quá ít. Spline giống bộ thước mềm đặt ở nhiều vùng trục x, rồi học cách cộng các thước. Giới hạn: nhóm giống nhau không có nghĩa nguyên nhân giống nhau; smoothing không tạo thêm quan sát thật.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bước1: đếm số dòng n và số fraud s trong nhóm. Bước2: n nhỏ làm tỷ lệ s/n rất nhiễu, nên thêm prior có trọng số α. Bước3: đổi tỷ lệ thành log-odds để phù hợp phép cộng margin. Bước4: nếu dùng nhãn chính dòng train khi tạo cột, downstream model được nhìn đáp án gián tiếp; phải chia inner folds để mã hóa nó từ các fold còn lại. Bước5: khi apply sang validation/test, dùng bảng học từ toàn phần train được phép.

**[Kiến thức nền]** Cross-fitting là đổi chỗ phần dùng để fit và phần nhận encoding sao cho mỗi dòng nhận một kết quả ngoài phần fit của nó. Không phải cứ gọi fit rồi transform cùng X là có cơ chế này; sklearn TargetEncoder phân biệt rõ [fit_transform và fit().transform()](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html).

**[Kiến thức nền]** Với spline, thêm một hệ số raw x chỉ cho một hướng tác động cố định; nhiều basis cho tác động thay đổi theo vùng. Uniform knots chia đều khoảng giá trị; quantile knots phân bổ theo mật độ dữ liệu. [SplineTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html) tạo B-spline basis; không đồng nhất với natural spline chỉ vì comment.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Trong phần dữ liệu được phép fit F, prior π là mean nhãn trong F. Với nhóm c:

```text
p_c = (s_c + α π)/(n_c+α)
z_c = log(p_c/(1-p_c))
```

**[Kiến thức nền]** Công thức này nghĩa là trộn tỷ lệ nhóm với tỷ lệ chung, nhóm nhiều quan sát được tin hơn. Nhóm chưa thấy n=s=0 trả về π. Với dòng train ở inner fold k, cả s, n và π phải tính trên `F \ k`, không dùng prior đã nhìn chính nhãn bị loại.

```text
Fit outer train F: với từng key, chia inner folds
  Mỗi inner held: fit bảng/prior trên F trừ held → encode held
Apply outer validation/test: dùng bảng/prior từ F
Fit scaler/knots/OHE trên fit_rows của scope đang học
```

**[Kiến thức nền]** Cơ sở minh họa spline dùng `h_k(x)=max(x-k,0)^3`; công thức này nghĩa là một thành phần cubic chỉ bắt đầu hoạt động sau knot k. Không phải các giá trị basis của SplineTransformer trong repo.

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám dòng nhóm A/B/C/D, α=2, hai inner folds. Mỗi nhóm có hai dòng ở hai folds khác nhau.

| Dòng | Nhóm | Fold nhận | y | n được phép | s được phép | π ngoài fold | p TE | logit TE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | A | 0 | 0.000000 | 1 | 0.000000 | 0.500000 | 0.333333 | -0.693147 |
| 1 | A | 1 | 0.000000 | 1 | 0.000000 | 0.500000 | 0.333333 | -0.693147 |
| 2 | B | 0 | 1.000000 | 1 | 0.000000 | 0.500000 | 0.333333 | -0.693147 |
| 3 | B | 1 | 0.000000 | 1 | 1.000000 | 0.500000 | 0.666667 | 0.693147 |
| 4 | C | 0 | 1.000000 | 1 | 1.000000 | 0.500000 | 0.666667 | 0.693147 |
| 5 | C | 1 | 1.000000 | 1 | 1.000000 | 0.500000 | 0.666667 | 0.693147 |
| 6 | D | 0 | 0.000000 | 1 | 1.000000 | 0.500000 | 0.666667 | 0.693147 |
| 7 | D | 1 | 1.000000 | 1 | 0.000000 | 0.500000 | 0.333333 | -0.693147 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dòng0 chỉ nhìn dòng 1 cùng nhóm và các nhóm ngoài fold 0: n=1, s=0, π=.5 nên p=(0+2 ×.5)/(1+2)=1/3. Đổi nhãn dòng 0 không đổi encoding dòng 0; lab đã kiểm điều này. Khi apply, dùng cả tám dòng:

| Nhóm apply | n | s | p | z |
| --- | --- | --- | --- | --- |
| A | 2 | 0.000000 | 0.250000 | -1.098612 |
| B | 2 | 1.000000 | 0.500000 | 0.000000 |
| C | 2 | 2.000000 | 0.750000 | 1.098612 |
| D | 2 | 1.000000 | 0.500000 | 0.000000 |
| E | 0 | 0 | 0.500000 | 0.000000 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Cùng nhìn đường cong trên tám x nhỏ bằng `z=-1+.4x+.2h0−.3h1`:

| x | x³ sau 0 | (x−1)³ sau 1 | z | sigmoid(z) |
| --- | --- | --- | --- | --- |
| 0.000000 | 0.000000 | 0 | -1.000000 | 0.268941 |
| 0.250000 | 0.015625 | 0 | -0.896875 | 0.289693 |
| 0.500000 | 0.125000 | 0 | -0.775000 | 0.315398 |
| 0.750000 | 0.421875 | 0 | -0.615625 | 0.350777 |
| 1.000000 | 1.000000 | 0.000000 | -0.400000 | 0.401312 |
| 1.250000 | 1.953125 | 0.015625 | -0.114062 | 0.471515 |
| 1.500000 | 3.375000 | 0.125000 | 0.237500 | 0.559097 |
| 2.000000 | 8.000000 | 1.000000 | 1.100000 | 0.750260 |

**[Kiến thức nền]** Các bảng được tạo bởi lab thư viện chuẩn; sklearn/SciPy không có trong interpreter audit nên chưa chạy lại B-spline transformer thật. Không ghi PASS cho việc tái tạo chính xác design matrix sklearn.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 81–107; [bản đọc](evidence/source_views/V3_code.py).

```python
    for col in (*CONTINUOUS_COLS, *CATEGORICAL_COLS, *COUNT_COLS, *BOOLEAN_COLS):
        k_idx += 1
        alpha = 50.0 if col in CONTINUOUS_COLS else 30.0
        iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
        add_enc(encode_bayesian_m_estimate(keys[("exact", col)], fit_rows, fit_labels, iid, alpha))

    for col in CONTINUOUS_COLS:
        for ktype in ("int", "dec", "cent_rem", "tens", "tenths"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))

    if variant == "A4":
        for col in CONTINUOUS_COLS:
            for ktype in ("last_dig", "first_dec", "lead1", "lead2", "int_div10"):
                if (ktype, col) in keys:
                    k_idx += 1
                    iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
                    add_enc(encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))
        for col in ("customer_age", "card_age_months"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[("int_div10", col)], fit_rows, fit_labels, iid, 50.0))
        for kname in ("bool_6bit", "cvv_auth", "mc_auth", "mc_newm", "ip_for", "chan_vpn", "chan_bill"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[("inter", kname)], fit_rows, fit_labels, iid, 30.0))
```

**[Từ repo]** Dòng81–85 lần lượt chọn cột, tăng chỉ số key, chọn alpha, tạo permutation riêng và gọi encoder exact. Dòng87–91 lặp các key digit nền; 93–107 chỉ thêm các key A4. Hai group biến tương đối/frequency phía sau không đọc nhãn. Hàm encoder cốt lõi ở V3 cell 7 tính prior/count/positives từ các rows được truyền và ghi đè train rows theo inner fold. Không fit bảng bằng validation labels.

**[Từ repo]** Spline/scaler thực sự ở V3 cell 10 dòng 145–151 và OHE ở157–158, bên trong fit_predict_glm; riêng V1 cell 7 dòng 75–79 fit spline trước CV trên train+test không nhãn.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Nhóm | [Từ repo] Giá trị thật | Tăng / giảm; lý do khả dĩ |
| --- | --- | --- |
| GLM V1 TargetEncoder | smooth50, cv5 | Smooth tăng kéo về prior; giảm nhạy nhóm. Thêm inner folds làm phần fit mỗi encoder lớn hơn nhưng tăng chi phí; không tự bảo đảm metric tốt. |
| GLM V3 exact | continuous α50; categorical/count/bool α30 | α tăng co mạnh hơn; giảm nhạy nhóm hiếm. [Suy luận] Các nhóm có độ hiếm khác nhau. |
| GLM digit / A4 thêm digit | α50; A4 interactions α30 | Cùng cơ chế smoothing, không phải logistic regularization C. |
| Tree V1/V3 int/dec | α100 | Co nhóm mạnh hơn exact. [Suy luận] Giảm noise của các phần số. |
| Tree exact / lead2 | α20 /50 | α thấp hơn cho exact không chứng minh exact luôn đáng tin hơn; là recipe đã chọn. |
| Số inner folds TE tự viết | 5; permutation theo key | Đổi số folds thay n của bảng và noise tương quan. Chưa có ablation mới trong lượt này. |
| Clip probability TE / meta | TE1e-6; V1 GLM logit clip1e-4 | Clip lớn hơn giới hạn tail margin mạnh hơn; nhỏ hơn cho tail lớn, nhạy giá trị sát0/1. |
| Spline | degree3; uniform10 cho risk/velocity; quantile7 nhóm khác; linear extrapolation; include_bias=False | Tăng degree/knots tăng độ linh hoạt và điều kiện số; kiểu knots/extrapolation là lựa chọn loại. |
| Frequency bins cây | 20 khoảng từ quantile edges | Thêm bin giữ chi tiết nhưng nhóm nhỏ hơn; giảm làm thô hơn. |
| OHE V3 | drop first, dense, float32, ignore unknown | Lựa chọn representation/bộ nhớ; không có thứ tự tăng/giảm. |

**[Từ repo]** Nguồn: V1 cell 9/13; V3 cell 7, 10, 12. Keybank/factorization dùng train+test không nhãn; các thống kê phụ thuộc nhãn phải theo fit_rows. [Suy luận] Chọn α nhằm kiểm soát phương sai là lý do thống kê hợp lý; không khẳng định repo chứng minh một α tối ưu chung.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Encoder Bayesian trong repo tính trực tiếp tỷ lệ có smoothing, không chạy một optimizer BCE riêng cho từng key. Downstream GLM/cây dùng các cột đó để tối ưu loss của mình. Spline cũng không học nhãn khi đặt knots theo x; β của các basis mới là phần fit theo y. AUC cuối phải đánh giá predictor ngoài mẫu, không chấm TE in-sample rồi coi đó là chất lượng mô hình.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Nhiễu nhóm hiếm, category chưa thấy và chuyển phân phối số làm TE kém ổn định. Cùng inner permutation ở nhiều key tương quan có thể khiến noise encoding đồng biến. Nhãn validation đi vào prior, group table hoặc phép chọn key đều có thể gây leakage, dù model.fit không thấy validation rows.

**[Từ repo]** V3 RESEARCH_STATE ghi negative pilot shared inner_ids và lỗi margin tạo chưa đúng nested scope; code cuối tách permutation và tạo clean margins. Đây là báo cáo lịch sử; lượt này chỉ kiểm self-exclusion trên toy và source, không chứng minh mọi nhánh lịch sử zero leakage.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Phiên bản | Encoder/spline |
| --- | --- |
| [Từ repo] V1 | Sklearn TE cho GLM; TE NumPy cho cây; spline merchant risk fit train+test trước folds. |
| [Từ repo] V3 | TE NumPy trên nhiều key; permutation độc lập; GLM spline/scaler fit trong scope; A4 thêm TE tương tác. |
| [Từ repo] V5.1 | Cùng các recipe chính; train encoding cross-fit, test encoding dùng full train; margin train còn một tầng inner CV nữa. |

**[Từ repo]** Nguồn: V1 cells7/9/13/15; V3 cell 10/12; V51 cells8/9/11. Thay đổi scope spline không đồng nghĩa đã định lượng riêng phần gain do scope ấy.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Không dùng validation trong model.fit là đủ.” Encoder/prior/selector cũng có thể đọc nhãn validation.
- **[Kiến thức nền]** “Cross-fit TE là chỉ bỏ chính dòng đó.” Code loại cả inner fold; phải dùng đúng tập ngoài fold.
- **[Kiến thức nền]** “Smoothing làm hết leakage.” Nó chỉ giảm độ nhạy, không xóa việc nhìn nhãn trái phép.
- **[Từ repo]** “Spline V1 được fit trong fold.” Code fit trên train+test trước CV.
- **[Kiến thức nền]** “Key code integer là ordinal risk.” Factorization chỉ định danh nhóm; TE mới ước lượng rủi ro.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao unseen group trả prior? Đáp: đặt s=n=0 vào công thức, còn απ/α=π.

**[Kiến thức nền]** Hỏi: Vì sao phải fit spline/scaler bên trong inner GLM khi dựng offset train? Đáp: inner held cần nhận cả representation và model được xây từ inner train; chỉ chia logistic cuối chưa đủ tái tạo quy trình ngoài mẫu.

**[Từ repo]** Hỏi: Category vocabulary từ train+test có phải cùng lỗi dùng test labels? Đáp: code dùng x không nhãn để factorize; đó là transductive preprocessing. Phải ghi đúng protocol, nhưng không gọi nó trực tiếp là đọc nhãn fraud test. Nguồn: V3 cell 5/7.

<a id="s14"></a>
## 14. Đầu vào chính xác và phạm vi nhãn

**[Từ repo]** Encoder nhận cột key toàn raw dataframe, chỉ số fit_rows, vector nhãn được phép và inner_ids cho fit_rows; trả cột số. Với outer validation/test, bảng nhóm không đọc nhãn apply. Không có 10 cột OOF mô hình làm input encoder này. Mẫu tám dòng ở mục6 cho thấy rõ y chỉ dùng phía bên kia inner split.

**[Kiến thức nền]** Việc không dùng chính y_i mới chứng minh self-exclusion của encoder ở scope đó; không chứng minh toàn bộ model selection/stacking đã độc lập ngoài mẫu.

<a id="s15"></a>
## 15. Mô phỏng trọn một lần chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Một lần chạy: chia tám dòng theo fold 0/1 → tính prior .5 ở phần ngoài fold → tính TE từng dòng bằng bảng khác fold → fit downstream trên tám cột train đã cross-fit → lập bảng từ tám dòng cho một apply group E → n=s=0 → p=.5 → logit0. Sau đó scaler của train và hệ số downstream đã fit mới biến logit này thành prediction cuối; không tự gọi TE .5 là xác suất cuối của ensemble.
