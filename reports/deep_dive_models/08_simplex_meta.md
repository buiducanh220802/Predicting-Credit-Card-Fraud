# 08. Simplex meta: học trọng số trên OOF chuẩn hóa

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13) · [14. Đầu vào chính xác và phạm vi nhãn](#s14) · [15. Mô phỏng trọn một lần chạy](#s15).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Simplex meta học cách chia tổng trọng số bằng một giữa các cột score đã căn thang, rồi dùng tổ hợp ấy làm score ensemble.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Weight đều giả định mọi predictor bổ sung như nhau; weight tùy ý không ràng buộc dễ khuếch đại những cột tương quan hoặc triệt lẫn nhau. Simplex giữ weights không âm và tổng bằng một; standardization giúp weight không chỉ phản ánh đơn vị margin lớn hay nhỏ. Ràng buộc này giảm một số tự do nhưng không tạo validation độc lập.

**[Từ repo]** V3/V5.1 học 10 weights từ OOF V3, không từ label test hoặc prediction train full-refit. Nguồn: V3 cell 18 dòng 20–79; V51 cell 6 blend; cell 13 dòng 23.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Mười cố vấn cùng báo một loại chỉ số sau khi đã căn đơn vị. Người điều phối phân một ngân sách tin tưởng tổng100%; không được vay thêm hoặc tin âm một cố vấn. Giới hạn: optimizer không hiểu chuyên môn của cố vấn; hai cố vấn dùng chung GLM không tự thành độc lập vì đều có weight.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bước1: ghép một cột OOF cho mỗi thành viên. Bước2: mean/std mỗi cột khác nhau nên fit chúng trên meta-train rồi transform cả meta-validation/test. Bước3: tìm w có tổng1, không âm. Bước4: BCE cần một thang logistic phù hợp nên source fit thêm scale a và intercept b để chọn w. Bước5: hàm trả riêng w; blend tính score chuẩn hóa có trọng số, rồi một Platt khác được fit ở cuối.

**[Từ repo]** Vì a, b trong optimizer không được trả, không mô tả output blend như thể đã áp đúng `a*(Zs@w)+b` riêng từng fold. Nguồn: V3 cell 18 dòng 28–43, 68–72. Source gọi “convex simplex”, nhưng tham số hóa chung a×w không tự có chứng minh strictly convex từ tên đó.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: weight, chuẩn hóa từng fold và calibration là ba phần khác nhau.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Z_ij là logit/margin thành viên j cho dòng i; μ_j, σ_j fit trên meta-train; y_i là nhãn. K=10 trong repo:

```text
S_ij=(Z_ij-μ_j)/max(σ_j,1e-6)
u_i=Σ_j w_j S_ij; q_i=a u_i+b
L=mean[log(1+exp(q_i))-y_i q_i]+1e-4 Σ_j w_j²
w_j≥0; Σ_j w_j=1; .1≤a≤10; -10≤b≤0
```

**[Kiến thức nền]** Công thức này nghĩa là căn thang các ý kiến, phối bằng một phân bổ ngân sách, chọn phân bổ theo log loss có penalty rồi giữ score u. SLSQP của SciPy là solver có ràng buộc dùng trong repo.

```text
Mỗi meta fold: fit μ,σ,w trên OOF của meta-train
              out_oof[validation]=S_validation@w
              out_test += S_test@w / số folds
Fit Platt chung từ score OOF; apply lên mean test score
```

**[Kiến thức nền]** Các μ, σ, w từng fold mới là predictor cụ thể; mean weights của một report không đủ tái tạo predictor nếu thiếu các μ, σ và từng bộ w.

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Sáu dòng fit và hai dòng apply; ba cột score đặt tay từ bài 07, không phải OOF thật của repo. Mean train = [-0.433782, -0.435514, -0.371180]; std train = [1.234413, 1.686285, 0.915573].

| Dòng | Vai trò | Logit ba cột | Ba cột đã chuẩn hóa | Score cuối u |
| --- | --- | --- | --- | --- |
| 0 | fit | [-2.197225, -1.734601, -1.098612] | [-1.428568, -0.770384, -0.794511] | -0.782041 |
| 1 | fit | [-1.386294, -2.944439, -0.847298] | [-0.771632, -1.487842, -0.520022] | -1.020240 |
| 2 | fit | [-0.405465, 0.619039, 0.200671] | [0.022939, 0.625371, 0.624582] | 0.624990 |
| 3 | fit | [-0.847298, -1.386294, -1.734601] | [-0.334990, -0.563832, -1.489146] | -1.010897 |
| 4 | fit | [1.386294, 1.098612, 0.405465] | [1.474447, 0.909767, 0.848261] | 0.880050 |
| 5 | fit | [0.847298, 1.734601, 0.847298] | [1.037805, 1.286921, 1.330836] | 1.308138 |
| 6 | apply | [0.405465, -0.200671, -1.386294] | [0.679875, 0.139266, -1.108721] | -0.463698 |
| 7 | apply | [2.197225, 1.386294, 2.944439] | [2.131383, 1.080368, 3.621360] | 2.308046 |

| Bước | Objective trước | Sau | w sau | a | b |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.240724 | 0.231061 | [0.321526, 0.338405, 0.340069] | 1.552329 | 0.000000 |
| 1 | 0.231061 | 0.222034 | [0.309709, 0.343504, 0.346787] | 1.602753 | 0.000000 |
| 2 | 0.222034 | 0.213587 | [0.297927, 0.348615, 0.353458] | 1.651396 | 0.000000 |
| 9 | 0.172628 | 0.167109 | [0.219191, 0.383781, 0.397029] | 1.950346 | 0.000000 |
| 29 | 0.102318 | 0.100251 | [0.059490, 0.464341, 0.476169] | 2.550148 | 0.000000 |
| 119 | 0.037607 | 0.037354 | [0.000000, 0.516851, 0.483149] | 3.790733 | 0.000000 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Solver lab là projected gradient có backtracking, không phải SLSQP và không tuyên bố nghiệm tối ưu toàn cục. Bắt đầu w đều, a1.5, b0; sau 120 bước w=[0.000000, 0.516851, 0.483149]; objective=0.037354. Lab kiểm weights không âm/tổng1 và loss không tăng qua các bước được lưu. Không áp a=3.790733 vào u khi mô phỏng blend repo; dùng Platt riêng ở bài 09.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 18, dòng 28–43; [bản đọc](evidence/source_views/V3_code.py).

```python
    def loss_and_grad(params):
        w = params[:k]
        a, b = params[k], params[k + 1]
        u = Zs @ w
        logits = a * u + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_part * logits) + 1e-4 * np.sum(w ** 2))
        diff = (expit(logits) - y_part) / n
        g_w = a * (Zs.T @ diff) + 2e-4 * w
        return loss, np.concatenate([g_w, [float(u @ diff), float(np.sum(diff))]])

    x0 = np.concatenate([np.full(k, 1.0 / k), [1.5, float(logit(np.clip(y_part.mean(), 1e-4, 1.0 - 1e-4)))]])
    bounds = [(0.0, 1.0)] * k + [(0.1, 10.0), (-10.0, 0.0)]
    cons = {"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0, "jac": lambda p: np.concatenate([np.ones(k), [0.0, 0.0]])}
    res = minimize(loss_and_grad, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
    w = np.maximum(res.x[:k], 0.0)
    return w / np.sum(w)
```

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 18, dòng 68–72; [bản đọc](evidence/source_views/V3_code.py).

```python
        elif method == "simplex_stdlogit":
            w = fit_simplex_logit_weights(Z_oof[tr], y_all[tr])
            mu, sd = Z_oof[tr].mean(0), np.maximum(Z_oof[tr].std(0), 1e-6)
            out_oof[va] = ((Z_oof[va] - mu) / sd) @ w
            out_test += (((Z_test - mu) / sd) @ w) / n_f
```

| Dòng | Ánh xạ |
| --- | --- |
| [Từ repo] 29–33 | Tách w, a, b; tính u rồi logit phục vụ BCE+L2. |
| [Từ repo] 34–36 | Gradient theo w, a, b; độ nhạy w có hệ số a. |
| [Từ repo] 38–41 | Khởi tạo, bounds, điều kiện tổng1 và gọi optimizer. |
| [Từ repo] 42–43 | Cắt sai số âm số học và normalize; chỉ trả w. |
| [Từ repo] 69–72 | Fit bằng meta-train, căn thang và chấm va/test; test average năm fold scores. |

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Tham số | [Từ repo] Giá trị | Tăng / giảm; lý do |
| --- | --- | --- |
| L2 weights | 1e-4 | Tăng kéo weights bớt tập trung; giảm cho tự do tập trung. [Suy luận] Hãm phần tự do nhỏ trong các cột tương quan. |
| w bounds/sum | [0, 1], Σw=1 | Đổi ràng buộc đổi họ meta; không có hướng “tăng tham số” thông thường. |
| a bounds / initial | [.1, 10], 1.5 | Mở bound cho scale rộng hơn; thu lại hạn chế logit fitting. |
| b bounds / initial | [−10, 0], logit(prior clipped1e-4) | Mở bound cho intercept rộng hơn; prior dùng nhãn meta-train. |
| std floor | 1e-6 | Tăng giảm khuếch đại cột ít biến thiên; giảm nhạy cột gần hằng. |
| optimizer/maxiter/ftol | SLSQP/200/1e-8 | Thêm iterations/tol nhỏ hơn đòi tính kỹ hơn; không tự giảm overfit. |
| Meta folds / seed | 5/42; diagnostic split7 | Thay split thay train/validation distribution; seed 7 chưa dựng lại base toàn pipeline. |

**[Từ repo]** Nguồn: V3 cell 18 dòng 20–43, 107–112; V51 cell 6 dòng 33–58. V5.1 thêm kiểm convergence/finite sau optimizer. Weights lịch sử dưới đây là **mean qua meta folds V3**, không là feature importance hoặc một vector xác nhận riêng của V5.1:

| Thành viên | Mean weight V3 |
| --- | --- |
| A3_GLM_Bag5 | 0.039454 |
| A4_GLM_Lead2 Slim_Bag5 | 0.087831 |
| B2_LGB_Leaves3_5 Seed | 0.127580 |
| B3_LGB_Depth2_5 Seed | 0.170782 |
| B5_LGB_GLMBoost_3 Seed | 0.090730 |
| B6_LGB_GLMBoost_5 Seed | 0.102194 |
| C0_XGB_Leaves3_5 Seed | 0.051790 |
| C2_XGB_GLMBoost_5 Seed | 0.113957 |
| D1_CatBoost_Sym_3 Seed | 0.132728 |
| D2_CatBoost_GLMBoost_5 Seed | 0.082954 |

**[Từ repo]** Nguồn trọng số: v3_manifest.json `mean_weights`, khớp final_ensemble_summary; không thay các bộ w, μ, σ từng fold bằng một mean vector để giả tái lập CSV.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Simplex tối ưu BCE có scale/intercept để tìm w, không trực tiếp AUC. Một bộ w có BCE tốt có thể khác bộ w có AUC tốt; script còn chọn phương pháp bằng AUC OOF. Vì vậy có cả loss-level fitting và metric-level selection; phải tính bất định do cả quá trình nếu muốn đánh giá kiến trúc độc lập.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Cột tương quan làm weight không ổn định dù prediction tổ hợp gần nhau. Std rất nhỏ có thể phóng đại noise. Fit meta trên OOF rồi dùng nhiều lần để chọn thành viên/rule tạo selection optimism, tức điểm sau chọn dễ lạc quan hơn chất lượng ngoài mẫu.

**[Từ repo]** Primary meta dùng lại bank OOF đã tạo; base predictions cho các dòng meta-train ở fold khác có thể được tạo bởi base fit đã thấy nhãn của meta-validation fold. Vì vậy không coi meta split là outer-nested độc lập của toàn pipeline. Nguồn: V3 cell 18 dòng 46–112; exp_e_ensemble.py dòng 120–192. Muốn kiểm toàn kiến trúc cần outer split ngoài cùng và dựng lại base/TE/meta trong outer train.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Mốc | Meta |
| --- | --- |
| [Từ repo] V1 | Không học simplex; rank weights cố định. |
| [Từ repo] V3 research | So nhiều cách meta; chọn simplex_stdlogit sau pruning. |
| [Từ repo] V3 notebook | Có10 members cố định; so equal_rank, equal_stdlogit, simplex_stdlogit. |
| [Từ repo] V5.1 | Luôn gọi simplex trên OOF V3; test input thay bằng full-refit vectors. |

**[Từ repo]** Nguồn: V1 cell 21; exp_e_ensemble.py; V3 cell 18; V51 cell 6/13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Weight17% là góp17%AUC.” Weight trên cột chuẩn hóa không có diễn giải đó.
- **[Từ repo]** “a, b optimizer được dùng trong blend.” Hàm trả w; Platt cuối là fit khác.
- **[Kiến thức nền]** “Tổng weights1 nghĩa toàn optimizer strictly convex.” Không suy ra từ ràng buộc simplex.
- **[Kiến thức nền]** “Mỗi cột OOF ngoài mẫu nên mọi split meta độc lập.” Nhãn validation có thể đã tham gia tạo các cột meta-train khác.
- **[Từ repo]** “Mean weights đủ tái tạo final test.” Thiếu các bộ chuẩn hóa và weights từng fold.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Tại sao không fit w trên train predictions của full models? Đáp: đó là prediction đã học nhãn từng dòng; meta dễ học mức tự tin in-sample không có ở test.

**[Từ repo]** Hỏi: Vì sao chuẩn hóa chỉ dùng meta-train? Đáp: source fit μ, σ trên Z[tr] và apply lên va/test, giúp giữ đúng scope của bước meta. Điều đó không thay thế outer validation của base pipeline. Nguồn: V3 cell 18 dòng 69–72.

**[Kiến thức nền]** Hỏi: Chuyển meta CV sang full refit có gì chưa được kiểm? Đáp: distribution của base margin có thể đổi khi fit nhiều dữ liệu hơn; cùng normalization/weight không bảo đảm tiếp tục phù hợp.

<a id="s14"></a>
## 14. Đầu vào chính xác và phạm vi nhãn

**[Từ repo]** Ma trận thật: hàng=699.960 train theo thứ tự CSV, cột=10 OOF margins (B2/B3 đổi từ probability); matrix test=299.984 ×10. Nhãn chỉ có bên train. V3 OOF dòng ở fold f do base fit không chứa dòng đó tạo ra; tuy nhiên “không chứa dòng” và “không phụ thuộc nhãn toàn meta-validation fold qua các hàng train khác” là hai điều khác nhau. Đọc [pipeline §OOF](10_pipeline_end_to_end.md#oof).

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Bảng tám dòng mục6 có 6 fit và2 apply; labels apply không dùng fit μ, σ, w. Các base columns ở toy được đặt tay; không giả gọi chúng là OOF của model đã train.

<a id="s15"></a>
## 15. Mô phỏng trọn một lần chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Một lần chạy đầy đủ: P8 ×3 → clip/logit → fit μ, σ trên 6 dòng → projected-gradient w, a, b trên 6 dòng → giữ riêng w → S8 ×3@w thành u8 → fit Platt một cột trên 6 dòng → sigmoid(a_cal×u+b_cal) cho8 dòng. Mọi u và probability được lưu tại [lesson_numbers.json](evidence/full_course/lesson_numbers.json), trường meta.rows; bài 09 in bảng cuối. Không dùng hai nhãn apply để học các tham số.
