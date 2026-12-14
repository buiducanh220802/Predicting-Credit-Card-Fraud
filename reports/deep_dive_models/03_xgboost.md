# 03. XGBoost: gradient, Hessian và base_margin

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** XGBoost dùng sai lệch và độ cong của loss để chọn phân vùng cây và mức sửa margin; trong C2 nó sửa tiếp từ GLM base_margin.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Boosting cần quyết định sửa nhóm nào và bao nhiêu. Chỉ nhìn phần dư p−y chưa cho biết cùng một mức sửa margin làm probability thay đổi mạnh tới đâu; độ cong h=p(1−p) bổ sung thông tin đó. Regularization và ràng buộc lá giúp tránh dùng một mức sửa quá mạnh cho nhóm thiếu dữ liệu.

**[Từ repo]** V1 XGB depth 2 không offset; V3 giữ C0 không offset và C2 có offset, thử C1 rồi bỏ. Nguồn: V1 cell 17; V3 cell 14; exp_c_xgb.py dòng 207–225.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Hãy hình dung chỉnh bộ giảm xóc: sai lệch cho biết cần đẩy theo chiều nào, độ cong cho biết hệ thống nhạy đến đâu với lực đẩy. Cây gom những dòng có thể dùng chung một lực sửa. Giới hạn: Hessian là đạo hàm của hàm số, không là một đại lượng vật lý; phép so sánh chỉ giúp nhớ vai trò mẫu số.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Cần hiểu cây → tổng các cây → loss theo margin → xấp xỉ Taylor bậc hai → giá trị lá có phạt → split gain. Taylor là xấp xỉ sự thay đổi của hàm quanh điểm hiện tại bằng đạo hàm bậc nhất và bậc hai. Sau đó mới thêm histogram để gom ứng viên split.

**[Kiến thức nền]** `lossguide` chọn lá đem lại mức giảm loss tốt để tách; `depthwise` ưu tiên theo tầng. `max_depth=0` không phải “cây độ sâu bằng không”; trong cấu hình lossguide ở đây nó bỏ giới hạn depth đó, còn max_leaves tiếp tục giới hạn số lá. Quy tắc base_margin được đối chiếu với [XGBoost Intercept](https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html).

**[Từ repo]** C0 đặt max_leaves=3; C2=5. C0 chọn rounds qua pilot nội bộ rồi refit outer train; C2 early stop khi fit trên một phần outer train. Không nên mô tả cả hai cùng một scope fit chỉ vì cùng xgboost.train. Nguồn: V3 cell 14 dòng 20–49, 71–90.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Với mức sửa `f_i` vào margin cũ, xấp xỉ thay đổi loss là `g_i f_i + 1/2 h_i f_i²`. Công thức này nghĩa là cộng hiệu ứng tuyến tính và hiệu ứng độ cong của một bước sửa. Trong một lá có cùng giá trị v:

```text
Q(v) = Gv + 1/2(H+λ)v²
v* = -G/(H+λ)
z_total(x) = m_GLM(x) + Σ_t η v_t,leaf(x)
p(x) = sigmoid(z_total(x))
```

**[Kiến thức nền]** Công thức này nghĩa là lấy điểm GLM làm nền, cộng từng sửa của cây rồi mới sigmoid một lần. λ co độ lớn lá; η co bước thêm cây. Không sigmoid m trước rồi truyền probability làm base_margin.

```text
Fit DMatrix(X_train, label=y, base_margin=m_train_OOF)
Lặp tính g,h trên margin tổng → chọn split/leaf → cập nhật
Predict DMatrix(X_apply, base_margin=m_apply), output_margin=True
Output đã là margin tổng; không cộng m_apply lần nữa
```

**[Từ repo]** Native Booster cần iteration_range để giới hạn đến best_iteration; source C2 truyền `(0,best_iteration+1)` tường minh. [Prediction guide](https://xgboost.readthedocs.io/en/stable/prediction.html); V3 cell 14 dòng 87–90.

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám margin nền dưới đây được tự đặt, λ=3, η=.025; mô phỏng một stump, không fit thư viện.

| Dòng | y | m nền | sigmoid(m) | g | h | ηv | m+ηv | p cuối |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.000000 | -1.800000 | 0.141851 | 0.141851 | 0.121729 | 0.004501 | -1.795499 | 0.142400 |
| 1 | 0.000000 | -1.200000 | 0.231475 | 0.231475 | 0.177894 | 0.004501 | -1.195499 | 0.232277 |
| 2 | 1.000000 | -0.900000 | 0.289050 | -0.710950 | 0.205500 | 0.004501 | -0.895499 | 0.289976 |
| 3 | 0.000000 | -0.200000 | 0.450166 | 0.450166 | 0.247517 | 0.004501 | -0.195499 | 0.451280 |
| 4 | 1.000000 | 0.100000 | 0.524979 | -0.475021 | 0.249376 | 0.004501 | 0.104501 | 0.526102 |
| 5 | 1.000000 | 0.400000 | 0.598688 | -0.401312 | 0.240261 | 0.004501 | 0.404501 | 0.599769 |
| 6 | 0.000000 | 1.100000 | 0.750260 | 0.750260 | 0.187370 | -0.004375 | 1.095625 | 0.749439 |
| 7 | 1.000000 | 1.600000 | 0.832018 | -0.167982 | 0.139764 | -0.004375 | 1.595625 | 0.831406 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Quét các ngưỡng chọn x≤2.500000; lá trái G=-0.763790, H=1.242277, v=0.180043; lá phải G=0.582278, H=0.327134, v=-0.175009. Lab lưu mọi ứng viên. Loss đổi từ 0.623025 thành 0.622279. Một số dòng có thể xấu đi dù loss trung bình giảm, vì dùng chung leaf correction.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 14, dòng 75–90; [bản đọc](evidence/source_views/V3_code.py).

```python

            d_fit = xgb.DMatrix(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], base_margin=m_tr[fit_rel], enable_categorical=True)
            d_es = xgb.DMatrix(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], base_margin=m_tr[es_rel], enable_categorical=True)
            d_va = xgb.DMatrix(X_df.iloc[va_i], base_margin=m_va, enable_categorical=True)
            d_te = xgb.DMatrix(X_df.iloc[n_train:n_total], base_margin=m_te, enable_categorical=True)

            xp = {
                "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": XGB_DEVICE,
                "grow_policy": "lossguide", "max_leaves": 5, "max_depth": 0, "learning_rate": 0.025,
                "subsample": 0.80, "colsample_bytree": 0.50, "min_child_weight": 10, "reg_lambda": 3.0,
                "max_bin": 256, "max_cat_to_onehot": 8, "seed": sd + fold, "nthread": CONFIG["N_JOBS"],
            }
            bst = xgb.train(xp, d_fit, num_boost_round=max_rnd, evals=[(d_es, "es")], early_stopping_rounds=150, verbose_eval=False)
            # output_margin=True includes base_margin natively
            oof_s[va_i] = bst.predict(d_va, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
            test_s += bst.predict(d_te, iteration_range=(0, bst.best_iteration + 1), output_margin=True) / len(CV_SPLITS)
```

| Dòng | Khái niệm |
| --- | --- |
| [Từ repo] 75–79 | Cùng feature, nhưng train/early-stop/apply có base_margin phù hợp từng tập. |
| [Từ repo] 81–86 | binary: logistic là loss; AUC chỉ là eval_metric; max_leaves giới hạn cấu trúc. |
| [Từ repo] 87 | Chọn số vòng trong inner validation, cap 3.500, patience 150. |
| [Từ repo] 89–90 | Lấy margin ở best range, đã gồm baseline; test còn average qua folds. |

<a id="s8"></a>
## 8. Siêu tham số trong dự án

**[Từ repo]** Nguồn: V1 cell 3/17; V3 cell 14; exp_c_xgb.py dòng 207–219; V51 cell 11 dòng 54–72.

| Tham số | V1 / C0 / C1 nghiên cứu / C2 | Tăng / giảm và lý do |
| --- | --- | --- |
| max_depth, max_leaves, grow_policy | 2, không truyền, không truyền / 0, 3, lossguide / 0, 4, lossguide / 0, 5, lossguide | Thêm depth/leaves tăng partition; giảm hạn chế tương tác. [Suy luận] C0/C2 giữ hai dạng tín hiệu. |
| learning_rate | .03 / .03 / .03 / .025 | Tăng sửa mạnh; giảm cần nhiều vòng. [Suy luận] Offset ưu tiên bước nhỏ. |
| num_boost_round | 3000 / cap 4500 rồi pilot×1.08 clip600–4400 / cùng cơ chế C0 / cap 3500 | Tăng ngân sách, không đảm bảo AUC tăng. V5.1 C0=2543, C2=844 từ median×1.10. |
| subsample | .8 tất cả | Tăng dùng nhiều dòng mỗi cây, giảm thêm nhiễu sampling. |
| colsample_bytree | .8 / .65 / .65 / .5 | Tăng dùng nhiều cột, giảm randomize mạnh hơn. |
| min_child_weight | V1 không truyền / 15 / 10 / 10 | Tăng yêu cầu Hessian lớn hơn trong lá; giảm cho phép lá yếu/hiếm. Đây không trực tiếp là số dòng. |
| reg_lambda | V1 không truyền / 3 / 2 / 3 | Tăng co leaf, giảm sửa mạnh hơn. |
| max_bin, max_cat_to_onehot | V1 không truyền / 256, 8 cho V3 | Nhiều bin phân giải mịn hơn; threshold onehot đổi cách xử lý categorical, không là số feature luôn được thêm. |
| objective, eval_metric, tree_method | binary: logistic, auc, hist | Lựa chọn kiểu; classification loss, AUC validation, histogram splits. |
| device | V1/V3 tự phát hiện CUDA rồi fallback CPU; V51 USE_GPU mặc định False | Thiết bị thực thi, không tự tạo thêm nhãn hoặc kiến trúc. |
| seed, nthread | V1 seed+fold, −1; V3 seed+fold, 6; V51 s+tag, ≤4 | Seed thay sampling/TE; thread là tài nguyên, không “độ học”. |
| early_stopping_rounds | V1 không dùng; V3 pilot/C2=150 | Tăng chờ lâu hơn trước khi dừng, giảm dễ dừng sớm vì noise. |
| enable_categorical, output_margin, iteration_range | True; True; [0, best+1) ở C2 | Công tắc input/output, không có hướng tăng/giảm; thiếu margin hoặc sai range đổi prediction. |

**[Từ repo]** Source V5.1 có rank: pairwise khi `rank=True`, nhưng full_refit gọi mặc định False. Không gán loss ranking cho C2 của V5.1. Nguồn: V51 cell 11 dòng 57–72, cell 13 dòng 17.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Binary logistic loss tối ưu xác suất từng dòng. AUC không phân biệt hai score có cùng thứ hạng dù thang khác; Hessian và gradient lại phụ thuộc thang margin. Vì thế offset sai thang có thể làm quá trình học rất khác dù baseline xếp hạng khá.

**[Từ repo]** C2 nhận GLM margin chứ không probability. Biến thể ranking nằm ngoài TASK refit; không giải thích gain C2 bằng việc trực tiếp tối ưu AUC.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Lỗi thường gặp là đưa probability vào base_margin, quên cấp base_margin khi predict, cộng hai lần hoặc dùng train margin in-sample. Cây cũng có thể underfit nếu min_child_weight lớn hay cap quá thấp; overfit nếu partition bám vào noise.

**[Từ repo]** Pilot C2 V5.1 có số vòng `[767,74,191,1284,900]`; rounds cuối844. Đây là độ nhạy early stopping thật trong artifact, không chứng minh một nguyên nhân public/private. C1 thay cả số lá/min_child_weight/λ, nên so C1–C0 không phải ablation một yếu tố. Nguồn: rounds_5 fold.csv; exp_c_xgb.py dòng 207–219.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Mốc | Hành vi |
| --- | --- |
| [Từ repo] V1 | Depth2, ba seed, fit 90% outer train, 3.000 vòng; output margin. |
| [Từ repo] V3 C0 | Năm seed, lossguide3 lá; pilot chọn rounds rồi fit cả outer train. |
| [Từ repo] V3 C1 | Thử4 lá, min_child10, λ2; bị pruning. |
| [Từ repo] V3 C2 | Năm seed, GLM base_margin, 5 lá, early stop nội bộ. |
| [Từ repo] V5.1 | Giữ C0/C2, fit toàn train với rounds chốt từ năm pilot. |

**[Từ repo]** Nguồn: V1 cell 17; V3 cell 14; exp_c_xgb.py; V51 cells11–13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “max_depth=0 là không có cây.” Với cấu hình này giới hạn lá vẫn hoạt động.
- **[Kiến thức nền]** “min_child_weight=10 là mười dòng.” Nó ràng buộc tổng Hessian.
- **[Từ repo]** “output_margin bỏ base_margin.” Khi DMatrix apply có baseline, code lấy margin tổng.
- **[Kiến thức nền]** “Giữ AUC GLM mà đổi thang margin không ảnh hưởng cây.” Gradient/Hessian thay đổi.
- **[Từ repo]** “C2 luôn train 80% toàn train.” V3 dùng inner early-stop subset; V5.1 final fit 100%.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao dùng Hessian? Đáp: để lượng hóa độ cong loss, biến tổng sai lệch thành mức sửa có quy mô hợp lý trong lá.

**[Từ repo]** Hỏi: Vì sao source không cộng GLM ngoài predict như LightGBM? Đáp: XGBoost nhận baseline trong DMatrix apply và đưa nó vào margin output; cộng ngoài sẽ đếm hai lần. Nguồn: V3 cell 14 dòng 75–90.

**[Kiến thức nền]** Hỏi: Lấy margin của full GLM trên chính train làm offset có ổn không? Đáp: các dòng train sẽ thấy điểm nền được học từ nhãn của mình; cần margin ngoài mẫu và các encoder cũng phải fit đúng bên trong split.
