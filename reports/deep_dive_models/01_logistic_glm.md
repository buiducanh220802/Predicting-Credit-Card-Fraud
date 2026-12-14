# 01. GLM: hồi quy logistic trên các cột đã biến đổi

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Hồi quy logistic cộng các đóng góp của feature trên thang log-odds rồi đổi tổng thành xác suất; spline và target encoding giúp các đóng góp ấy diễn tả quan hệ phức tạp hơn một đường thẳng trên dữ liệu thô.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Nếu chỉ cộng trực tiếp amount, velocity và các cờ, mô hình buộc mỗi biến số có tác động tuyến tính lên log-odds. Một rủi ro tăng rồi giảm theo merchant risk không vừa với một hệ số duy nhất. Ta có thể biểu diễn cùng một biến bằng nhiều cột đường cong và nhóm rủi ro, sau đó vẫn học một bộ hệ số tuyến tính.

**[Từ repo]** V1 dùng LogisticRegression trên các block đã biến đổi, không phải logistic raw 24 cột. V3 A3/A4 tiếp tục dùng logistic; phần thay đổi lớn là representation, phạm vi fit và averaging. Nguồn: V1 cell 13 dòng 41–127; V3 cell 10 dòng 138–166, 254–255.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Hãy nghĩ tới bảng tính chấm điểm giao dịch: mỗi dấu hiệu đóng góp một số điểm, cộng cả mức nền, rồi dùng một bảng đổi điểm sang xác suất. Spline giống nhiều thước đo mềm cho các vùng của một biến; TE giống bản tóm tắt rủi ro của một nhóm từ hồ sơ được phép xem. Giới hạn: hệ số không phải ý kiến chủ quan hay bằng chứng nhân quả; các cột tương quan có thể chia nhau một tác động.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bước 1: học một điểm `z=b+βx` để giữ thứ tự mức rủi ro. Điểm này có thể âm hoặc lớn hơn một, nên cần bước 2: dùng sigmoid đưa nó về 0–1. Bước 3: cần quyết định bộ hệ số nào tốt; log loss phạt cả độ tự tin sai. Bước 4: nhiều cột hoặc cột hiếm dễ tạo hệ số quá lớn, nên thêm regularization. Bước 5: một đường thẳng trên x không uốn được, nên đổi x thành các basis spline và TE rồi cộng trên các cột ấy.

**[Kiến thức nền]** “Tuyến tính” ở đây là tuyến tính theo hệ số trên design matrix cuối, không buộc đồ thị xác suất theo amount thô là đường thẳng. Design matrix là ma trận từng dòng giao dịch, từng cột biểu diễn số đưa vào solver. [Bài encoder](06_target_encoding_splines.md) giải thích cách tạo các cột này.

**[Từ repo]** A3 gọi recipe `A1,C=1.0`; A4 gọi `A4,C=0.5`. A1 thí nghiệm một seed trước đó dùng `C=0.5`, nên tên recipe A1 không đồng nghĩa artifact A1 và A3 giống nhau. Nguồn: V3 cell 10 dòng 254–255; exp_a_glm.py dòng 373, 393.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: logistic đơn giản ở quy tắc cộng, nhưng chất lượng phụ thuộc các cột được đưa vào phép cộng.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Với dòng i và cột j, `x_ij` là feature, `β_j` là hệ số, b là intercept, `y_i∈{0,1}` là nhãn:

```text
z_i = b + Σ_j β_j x_ij
p_i = 1/(1+exp(-z_i))
L = mean_i[log(1+exp(z_i)) - y_i z_i] + λ/2 Σ_j β_j²
∂L/∂β_j = mean_i[(p_i-y_i)x_ij] + λβ_j
∂L/∂b = mean_i[p_i-y_i]
```

**[Kiến thức nền]** Công thức này nghĩa là so xác suất hiện tại với nhãn, quy lỗi về mỗi cột bằng cách nhân giá trị cột, rồi điều chỉnh hệ số theo hướng giảm loss. λ là độ phạt tự quy ước trong biểu thức toán; không tự đồng nhất `λ=1/C` nếu chưa xét cách sklearn chuẩn hóa loss và sample weight.

```text
Fit: chỉ fit encoder/scaler/spline trên train được phép → tạo X_fit
     tìm β,b giảm loss → lưu cả transform và hệ số
Predict: transform dòng mới bằng các phép đã fit → z → sigmoid(z)
```

**[Từ repo]** V3 solver là `lbfgs`, một thuật toán dùng thông tin độ cong xấp xỉ để tìm nghiệm; không chạy đúng một bước gradient tay như lab. Nguồn: V3 cell 10 dòng 164–166. Định nghĩa logistic được đối chiếu với [sklearn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám dòng sau khởi tạo w=b=0, nên p=0.5. Chỉ một feature x, chưa có penalty trong bước minh họa.

| Dòng | x | y | p ban đầu | p−y | (p−y)x | z sau bước | p sau bước |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | -3.000000 | 0.000000 | 0.500000 | 0.500000 | -1.500000 | -0.600000 | 0.354344 |
| 1 | -2.000000 | 0.000000 | 0.500000 | 0.500000 | -1.000000 | -0.400000 | 0.401312 |
| 2 | -1.000000 | 1.000000 | 0.500000 | -0.500000 | 0.500000 | -0.200000 | 0.450166 |
| 3 | 0.000000 | 0.000000 | 0.500000 | 0.500000 | 0.000000 | 0.000000 | 0.500000 |
| 4 | 1.000000 | 1.000000 | 0.500000 | -0.500000 | -0.500000 | 0.200000 | 0.549834 |
| 5 | 2.000000 | 1.000000 | 0.500000 | -0.500000 | -1.000000 | 0.400000 | 0.598688 |
| 6 | 3.000000 | 0.000000 | 0.500000 | 0.500000 | 1.500000 | 0.600000 | 0.645656 |
| 7 | 4.000000 | 1.000000 | 0.500000 | -0.500000 | -2.000000 | 0.800000 | 0.689974 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Trung bình cột `(p−y)x` = -0.500000; trung bình `(p−y)` = 0.000000. Với bước học tự đặt 0.4: `w=0−0.4×(−0.5)=0.2`, b=0. Loss giảm từ 0.693147 xuống 0.620191. Đây là phép tính đã chạy trong `course_math.logistic_encoding`, không phải CV AUC hoặc một lần fit sklearn. Dòng 2 có nhãn 1 nhưng z âm, cho thấy một bước đơn giản chưa sửa hết lỗi.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 10, dòng 138–166; [bản đọc](evidence/source_views/V3_code.py).

```python
def fit_predict_glm(static: dict, keys: dict, y_vec: np.ndarray, fit_rows: np.ndarray, apply_rows: np.ndarray, seed_base: int, variant: str, C_val: float):
    te_fit, te_app = compute_te_and_rel_block(static, keys, y_vec, fit_rows, apply_rows, seed_base, variant)
    sc_lin = StandardScaler()
    X_lin_fit = sc_lin.fit_transform(static["X_lin_raw"][fit_rows]).astype(np.float32)
    sc_log = StandardScaler()
    X_log_fit = sc_log.fit_transform(static["X_log_raw"][fit_rows]).astype(np.float32)

    sp_u = SplineTransformer(n_knots=10, degree=3, knots="uniform", extrapolation="linear", include_bias=False)
    sc_su = StandardScaler()
    X_su_fit = sc_su.fit_transform(sp_u.fit_transform(static["sp_unif_all"][fit_rows])).astype(np.float32)

    sp_q = SplineTransformer(n_knots=7, degree=3, knots="quantile", extrapolation="linear", include_bias=False)
    sc_sq = StandardScaler()
    X_sq_fit = sc_sq.fit_transform(sp_q.fit_transform(static["sp_quan_all"][fit_rows])).astype(np.float32)

    sc_te = StandardScaler()
    X_te_fit = sc_te.fit_transform(te_fit).astype(np.float32)
    del te_fit

    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    X_cat_fit = ohe.fit_transform(static["cat_df"].iloc[fit_rows])

    X_fit = np.hstack([X_lin_fit, X_log_fit, static["X_bool_all"][fit_rows], X_cat_fit, X_su_fit, X_sq_fit, X_te_fit]).astype(np.float32)
    del X_lin_fit, X_log_fit, X_cat_fit, X_su_fit, X_sq_fit, X_te_fit
    gc.collect()

    max_it = 200 if CONFIG["QUICK_RUN"] else 600
    clf = LogisticRegression(C=C_val, solver="lbfgs", max_iter=max_it, tol=1e-4)
    clf.fit(X_fit, y_vec[fit_rows])
```

| Dòng code | Ý nghĩa |
| --- | --- |
| [Từ repo] 139 | Tạo block TE và thống kê tương đối với fit_rows, apply_rows rõ ràng. |
| [Từ repo] 140–143 | Học mean/std của block tuyến tính và log trên fit_rows. |
| [Từ repo] 145–151 | Học knots và scaler của hai nhóm spline trong scope fit. |
| [Từ repo] 153–158 | Chuẩn hóa TE và học OHE; apply không được fit lại. |
| [Từ repo] 160 | Ghép mọi block thành X_fit. Đây mới là input logistic. |
| [Từ repo] 164–166 | Đặt ngân sách solver, khởi tạo LogisticRegression và fit bằng nhãn fit_rows. |

**[Từ repo]** Dòng 170–180 dùng `.transform` trên apply_rows và `decision_function`, nên trả margin. A3/A4 lấy trung bình margin qua seed, không lấy trung bình β của các mô hình có encoding khác nhau.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

**[Từ repo]** Bảng ghi các giá trị được truyền tường minh; tham số mặc định thư viện không tự coi đã khóa. Nguồn: V1 cell 13 dòng 64–126; V3 cell 10 dòng 145–165, 254–255; V51 cell 9.

| Tham số | Giá trị thật | Tăng / giảm điều gì? | Lý do khả dĩ |
| --- | --- | --- | --- |
| C | V1=1; A1/A2=0.5; A3=1; A4=0.5 | Tăng thường giảm phạt hệ số; giảm tăng shrinkage. | [Suy luận] Cân bằng độ uốn do nhiều cột và phương sai; A3/A4 có sàng lọc C trong script. |
| max_iter | V1=500; V3/FULL=600 | Tăng cho solver thêm bước; giảm có thể dừng trước hội tụ. Không trực tiếp tăng capacity như thêm cây. | [Suy luận] Giới hạn thời gian fit. |
| solver, tol | V3=`lbfgs`, 1e-4 | Đổi solver thay thuật toán tìm nghiệm; tol nhỏ đòi nghiệm chính xác hơn. V1 không ghi hai giá trị này tường minh. | [Suy luận] Dữ liệu dense phù hợp solver trơn. |
| n_knots / degree | Uniform=10; quantile=7; degree=3 | Thêm knots tăng khả năng uốn; bớt knots làm trơn hơn. | [Từ repo] Risk tail thiếu knots được ghi trong RESEARCH_STATE, mục Diagnostics. |
| knots / extrapolation / include_bias | uniform hoặc quantile; linear; False | Đây là lựa chọn kiểu, không có hướng “tăng/giảm”. Quyết định đặt knots, ra ngoài miền và cột basis bỏ đi. | [Suy luận] Tránh dư intercept và kiểm soát vùng ngoài train. |
| OneHotEncoder | drop=first; sparse_output=False; handle_unknown=ignore; dtype=float32 trong V3 | Không phải tham số tăng/giảm; quyết định mã hóa và bộ nhớ. | [Suy luận] Ghép được các block dense, xử lý category apply chưa thấy. |
| Seed / averaging | A3/A4 5 seed; inner margins 2 seed | Thêm seed giảm một phần biến thiên encoding, tăng số fit; không tăng nhãn. | [Suy luận] Ổn định TE. |

**[Từ repo]** Alpha TE, clip, permutation và các block feature liệt kê đầy đủ ở [bài 06](06_target_encoding_splines.md); đây là siêu tham số encoder, không phải hệ số β được học.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** BCE liên quan xác suất: dự đoán 0.99 cho nhãn 0 bị phạt mạnh hơn 0.6. AUC chỉ xét ai đứng trước ai giữa fraud và non-fraud. Hạ BCE có thể giữ nguyên, tăng hoặc giảm AUC; không được đổi tên loss thành AUC vì notebook in `roc_auc_score`.

**[Từ repo]** GLM dùng LogisticRegression; AUC được tính sau fit trong hàm đăng ký/evaluate. A3 margin còn được dùng làm offset, nên calibration/độ lớn margin có ảnh hưởng tới cây residual, vượt ra ngoài trọng số ensemble trực tiếp. Nguồn: V3 cell 8 dòng 39–63, cell 10 dòng 215–249.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Underfit xảy ra khi design matrix thiếu dạng cong hoặc tương tác cần thiết. Overfit xảy ra khi cột hiếm cho phép hệ số bám vào quá ít nhãn; tương quan giữa cột làm hệ số riêng lẻ kém ổn định. Không chuẩn hóa hoặc không hội tụ cũng có thể làm dự đoán lệch mà không phải thiếu capacity.

**[Từ repo]** A2 thêm lưới OHE 2D và có OOF lịch sử 0.9504059, thấp hơn A1 0.9504560; report quy đây là biến thiên ở Fold 4, rồi thiết kế A4 slim. Đây là dấu hiệu trong lần thử đã lưu, không phải chứng minh mọi OHE 2D đều xấu. Nguồn: experiments.jsonl dòng 1–2; FINAL_RESEARCH_REPORT §4.2. V1 TargetEncoder không truyền random_state, nên không hứa train scratch sẽ tái tạo byte-identical. Nguồn: V1 cell 13 dòng 65–75.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Phiên bản | Cấu hình/đầu vào/vai trò |
| --- | --- |
| [Từ repo] V1 | Logistic + TE sklearn + spline một biến fit trước CV; base duy nhất của họ tuyến tính. |
| [Từ repo] V3 A1 → A3 | A1 một seed, C=0.5; A3 năm seed, C=1, cùng recipe A1; A3 còn dựng margin nền. |
| [Từ repo] V3 A2 → A4 | A2 có OHE 2D; A4 bỏ block này, giữ TE digit/tương tác gọn hơn, C=0.5, năm seed. |
| [Từ repo] V5.1 | Giữ A3/A4; fit GLM apply trên 100% train, train offset vẫn inner OOF. |

**[Từ repo]** Nguồn: V1 cells 7/13; V3 cell 10; exp_a_glm.py dòng 372–395; exp_a4_b6.py dòng 22–48; V51 cell 11 dòng 5–19.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Logistic là đường thẳng xác suất.” Đúng là tuyến tính trên margin theo các cột cuối; sigmoid và basis làm đồ thị xác suất cong.
- **[Từ repo]** “A3 là recipe A3.” Lệnh gọi là recipe A1, C=1, năm seed.
- **[Kiến thức nền]** “C lớn là phạt mạnh.” Với tham số C truyền trong code này, hướng regularization ngược lại.
- **[Kiến thức nền]** “TE chỉ là format dữ liệu.” TE học nhãn và phải giữ scope fit.
- **[Kiến thức nền]** “Mean hệ số bằng mean prediction.” Các encoder khác nhau và sigmoid phi tuyến khiến phép đổi chỗ này không hợp lệ nói chung.
- **[Từ repo]** “209/248 cột là bất biến.” Đây là metadata lịch sử; category hiện diện trong fold có thể làm shape thay đổi.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao logistic học được đuôi rủi ro không đơn điệu? Đáp: vì đầu vào có nhiều basis spline; hệ số cộng các basis thành một đường cong. Không phải solver tự biến một cột raw thành spline.

**[Từ repo]** Hỏi: Vì sao A3 weight trực tiếp thấp chưa đủ kết luận có thể bỏ? Đáp: A3 còn cung cấp margin cho B5/B6/C2/D2; ablation chỉ bỏ cột A3 không xóa toàn bộ phụ thuộc đó. Nguồn: V3 cells 10, 12, 14, 16, 18.

**[Kiến thức nền]** Hỏi: Tăng max_iter có chữa overfit không? Đáp: nó chủ yếu giúp hội tụ tới mục tiêu đã đặt. Muốn đổi overfit cần xét representation, regularization và validation; dừng solver sớm không thay thế thiết kế đó.
