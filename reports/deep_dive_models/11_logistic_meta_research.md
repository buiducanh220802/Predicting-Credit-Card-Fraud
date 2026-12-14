# 11. Logistic stacking: phương án meta đã thử trong V3

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13) · [14. Đầu vào chính xác và phạm vi nhãn](#s14) · [15. Mô phỏng trọn một lần chạy](#s15).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Logistic stacking học một phép cộng có intercept từ nhiều score nền, cho phép hệ số không bị giới hạn không âm hay tổng bằng một.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Simplex hạn chế cách phối. Một meta logistic thông thường có thể dùng hệ số âm để điều chỉnh phần lặp giữa các cột, hoặc đổi tổng scale bằng chính hệ số của nó. Sự tự do ấy có thể hữu ích hoặc tăng phương sai khi score tương quan. Đây là một lựa chọn cần validation, không một tầng bắt buộc thêm sau simplex.

**[Từ repo]** Script V3 thử lr_stdlogit và không chọn nó làm final; Platt final là logistic một cột khác. Nguồn: exp_e_ensemble.py dòng 175–184, 267–278, 313–331.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Người điều phối được phép tăng/giảm điểm của từng ý kiến và cộng một mức nền chung, thay vì chia một ngân sách dương cố định. Giới hạn: một hệ số âm không có nghĩa model đó “dự đoán ngược”; trong các cột tương quan, nó có thể bù phần trùng nhau và dễ thay đổi theo sample.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Từ bài 01 giữ nguyên logistic loss, nhưng thay x là feature giao dịch bằng các cột logit OOF. Cần chuẩn hóa để penalty không ưu tiên cột vì đơn vị đo. Khác bài 08, không dùng constraints Σβ=1, β≥0. Khác bài 09, có K cột input thay vì một score. L2 hãm hệ số; các cột quá tương quan vẫn làm diễn giải coefficient khó.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: GLM nền, logistic meta và Platt có thể dùng cùng class nhưng nhận ba loại input và có ba vai trò khác nhau.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Với S là OOF standardized logits:

```text
q_i=b+Σ_j β_j S_ij
L=mean[softplus(q_i)-y_i q_i]+λ/2 Σ_j β_j²
β_new=β-η[mean((p-y)S)+λβ]
```

**[Kiến thức nền]** Công thức này nghĩa là học logistic trên các ý kiến dự đoán. β có thể âm và tổng không buộc bằng một. λ trong lab là một quy ước tự đặt; source sklearn dùng C nên không tự suy λ của lab là đúng C trong run lịch sử.

```text
Fit scaler trên meta-train → transform tr/va/test
Fit logistic trên S_train,y_train
Lưu decision_function cho va; average test margins qua meta folds
```

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dùng cùng sáu dòng fit/hai apply của bài 08, λtoy=.1, step=.2, 160 cập nhật.

| Bước trước update | β | b | Gradient β | BCE |
| --- | --- | --- | --- | --- |
| 0 | [0.000000, 0.000000, 0.000000] | 0.000000 | [-0.422532, -0.470343, -0.467280] | 0.693147 |
| 1 | [0.084506, 0.094069, 0.093456] | 0.000000 | [-0.355028, -0.399898, -0.398476] | 0.577697 |
| 159 | [0.660356, 0.894525, 0.920424] | 0.120422 | [0.000182, -0.000126, -0.000202] | 0.114979 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Hệ số cuối β=[0.660319, 0.894550, 0.920464], b=0.120596. Ở ví dụ này cả ba dương; điều đó không tạo ràng buộc dấu cho mọi dữ liệu.

| Dòng | Vai trò | Ba input S | q | sigmoid(q) |
| --- | --- | --- | --- | --- |
| 0 | fit | [-1.428568, -0.770384, -0.794511] | -2.243181 | 0.095939 |
| 1 | fit | [-0.771632, -1.487842, -0.520022] | -2.198538 | 0.099882 |
| 2 | fit | [0.022939, 0.625371, 0.624582] | 1.270074 | 0.780755 |
| 3 | fit | [-0.334990, -0.563832, -1.489146] | -1.975685 | 0.121780 |
| 4 | fit | [1.474447, 0.909767, 0.848261] | 2.688828 | 0.936364 |
| 5 | fit | [1.037805, 1.286921, 1.330836] | 3.182081 | 0.960154 |
| 6 | apply | [0.679875, 0.139266, -1.108721] | -0.326426 | 0.419110 |
| 7 | apply | [2.131383, 1.080368, 3.621360] | 5.827765 | 0.997064 |

**[Kiến thức nền]** Đây là gradient descent toy; chưa chạy sklearn optimizer hoặc tái tạo AUC meta thật.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `research_v3.zip!research_v3/scripts/exp_e_ensemble.py`, dòng 175–184; [bản đọc](evidence/source_views/exp_e_ensemble.py).

```python
        elif method == "lr_stdlogit":
            sc = StandardScaler()
            Xtr = sc.fit_transform(Z_oof[tr])
            Xva = sc.transform(Z_oof[va])
            Xte = sc.transform(Z_test)
            clf = LogisticRegression(C=C_lr, max_iter=1000)
            clf.fit(Xtr, y_all[tr])
            out_oof[va] = clf.decision_function(Xva)
            out_test += clf.decision_function(Xte) / 5.0
            w = clf.coef_[0] / max(np.sum(np.abs(clf.coef_[0])), 1e-9)
```

**[Từ repo]** Dòng176–179 fit scaler trên tr và transform va/test; 180–181 fit logistic; 182–183 dùng decision_function để gán OOF và average test. Dòng184 normalize coefficients để báo cáo mean weight; normalization đó không được dùng thay prediction của classifier ở182–183. Không nhầm “weight được in” với hệ số predictor đã fit.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Tham số | [Từ repo] Giá trị | Tăng / giảm; lý do |
| --- | --- | --- |
| C_lr full-pool | .01, .05, .20 | C tăng giảm regularization, cho coefficient tự do hơn; giảm hãm mạnh. [Từ repo] Đây là grid đã thử, không phải ba model đều vào final. |
| C_lr post-pruning | .05, .20 | Không còn C=.01 ở vòng so sau pruning. |
| max_iter | 1000 | Tăng cho hội tụ, không tự thêm feature. |
| StandardScaler | fit tr; transform va/test | Không là scalar tăng/giảm; quyết định phạm vi fit và penalty geometry. |
| K input | Số members trong pool/subset | Thêm cột tăng tự do và compute; có thể tăng phương sai. |
| meta folds | 5, dùng fold_vec đã có | Không dựng lại base models cho từng meta split. |

**[Từ repo]** Nguồn: exp_e_ensemble.py dòng 120–192, 267–278, 313–323. Solver/penalty mặc định khác không được set tường minh trong constructor ở180; không hứa pin chúng cho mọi package version.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Logistic meta tối ưu BCE với regularization; selector so AUC của các method. Nếu coefficients được normalize lại mà bỏ intercept hoặc scale, score có thể đổi quan hệ giữa folds dù AUC trong từng fold riêng được giữ bởi scale dương. Source dùng classifier prediction, nên phải tái tạo đúng predictor chứ không chỉ lấy normalized weights.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Multicollinearity, tức các cột gần phụ thuộc tuyến tính, làm coefficient nhạy với sample; β âm lớn và β dương lớn có thể bù nhau. C quá lớn hoặc chọn C nhiều lần trên cùng OOF dễ overfit selection. C quá nhỏ có thể làm score giữa folds chênh thang hoặc bỏ tín hiệu yếu.

**[Từ repo]** FINAL_RESEARCH_REPORT §5.1 ghi lr_stdlogit(C=.05)0.9510207, thấp hơn simplex0.9510771 trong so sánh đã lưu. Không dùng chênh ấy để khẳng định logistic meta luôn kém simplex.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Mốc | Vai trò |
| --- | --- |
| [Từ repo] V1 | Logistic là base model, không phải meta K-cột. |
| [Từ repo] V3 research | lr_stdlogit là phương pháp ứng viên. |
| [Từ repo] V3 final/V5.1 | Chọn simplex; logistic một cột vẫn dùng cho calibration, không đồng nghĩa giữ lr_stdlogit. |

**[Từ repo]** Nguồn: V1 cell 13; exp_e_ensemble.py; V3 cell 18/20; V51 blend/calibrated.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Cùng LogisticRegression là cùng mô hình.” Input và vai trò quyết định bài toán.
- **[Kiến thức nền]** “β phải không âm.” Đó là ràng buộc simplex, không phải logistic thường.
- **[Từ repo]** “Dòng184 normalized weights là predictor ở182.” Prediction dùng classifier đã fit.
- **[Kiến thức nền]** “Negative β chứng minh model vô ích.” Nó có thể bù cột tương quan.
- **[Từ repo]** “V5.1 học cả logistic K-cột rồi simplex.” Không có đường gọi đó trong refit.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao cần OOF thay prediction train thường? Đáp: meta phải học quan hệ của những score phản ánh khả năng ngoài mẫu, không độ tự tin khi model vừa thấy nhãn dòng.

**[Kiến thức nền]** Hỏi: Tại sao chuẩn hóa trước L2? Đáp: cùng penalty trên coefficient sẽ có ý nghĩa khác nếu một cột có độ lớn gấp nhiều lần cột khác.

**[Từ repo]** Hỏi: Nếu bỏ lr_stdlogit khỏi V5.1 thì sao? Đáp: nó vốn không là method được chọn trong predictor ấy; việc bỏ một ứng viên nghiên cứu không đồng nghĩa bỏ một base member. Nguồn: V51 blend.

<a id="s14"></a>
## 14. Đầu vào chính xác và phạm vi nhãn

**[Từ repo]** Input giống ma trận score meta của bài 08: một cột OOF mỗi base candidate, labels train tách riêng; test có cùng cột theo cùng thứ tự. Nguy cơ meta leakage của bank OOF tái sử dụng vẫn áp dụng. Không có raw merchant_category hoặc amount ở tầng này trừ khi chúng đã ảnh hưởng base prediction.

<a id="s15"></a>
## 15. Mô phỏng trọn một lần chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** P8 ×3 → logit → μ, σ fit trên 6 dòng → S → gradient descent học β, b trên 6 dòng → q8 → sigmoid. Dòng0 có S=[-1.428568, -0.770384, -0.794511]; q=-2.243181; p=0.095939. Tám kết quả đầy đủ ở mục6; hai dòng apply dùng cùng scaler/coefficient.
