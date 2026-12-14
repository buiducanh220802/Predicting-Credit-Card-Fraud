# 04. CatBoost: cây đối xứng và baseline

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** CatBoost trong họ cây của dự án tạo một cách phân vùng khác để sửa margin, với các cây đối xứng và khả năng nhận cột categorical.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Các thư viện có thể dùng cùng loss nhưng tìm các phân vùng khác nhau do cấu trúc cây, mã hóa category và thuật toán tìm split. Một thành viên có AUC riêng thấp hơn vẫn có thể bổ sung cho ensemble nếu sửa những cặp mà các thành viên khác xếp sai.

**[Từ repo]** D1 là cây không offset; D2 dùng GLM baseline. Cả hai giữ trong 10 thành viên dù D1 có OOF riêng 0.9498938, thấp hơn nhiều thành viên khác. Nguồn: V3 cell 16; experiments.jsonl dòng 15–16; manifest members.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Cây đối xứng giống một phiếu kiểm tra: tất cả giao dịch trả lời cùng câu hỏi thứ nhất, sau đó cùng câu hỏi thứ hai, rồi điểm cuối phụ thuộc tổ hợp câu trả lời. Cây thường có thể hỏi câu khác nhau ở hai nhánh cùng tầng. Giới hạn: cùng điều kiện ở mỗi tầng không có nghĩa mọi lá có cùng điểm; dữ liệu trong các lá vẫn khác nhau.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bắt đầu từ cây có hai nhánh. Thêm một tầng cho phép bốn tổ hợp; cây đối xứng dùng chung điều kiện tầng đó ở mọi nhánh. Sau đó cộng nhiều cây có cấu trúc như vậy bằng boosting. CatBoost còn có cách xử lý category bằng one-hot hoặc thống kê theo nhãn có kiểm soát. Không được gộp “ordered target statistics”, tức mã hóa bằng các mẫu đi trước trong một thứ tự, với “Ordered boosting”, tức một chế độ huấn luyện: đó là hai khái niệm liên quan nhưng khác nhau.

**[Kiến thức nền]** Grow policy SymmetricTree và one_hot_max_size được mô tả trong [CatBoost common parameters](https://catboost.ai/docs/en/references/training-parameters/common). Repo không truyền boosting_type hay grow_policy tường minh; vì vậy mô tả cơ chế symmetric theo policy mặc định được ghi trong tài liệu, nhưng không tự khẳng định run lịch sử đã ép Ordered boosting. Các TE tự viết trong 69 cột vẫn là bước riêng trước CatBoost.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: CatBoost không đồng nghĩa mọi category luôn được target-encode, và tên thư viện không đủ xác định mọi default của lần chạy.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Đặt `q_d(x)` là câu trả lời 0/1 cho điều kiện tại tầng d. Cây đối xứng độ sâu D xác định:

```text
leaf_id(x) = Σ_(d=0..D-1) 2^d q_d(x)
z(x) = m(x) + Σ_t η v_t,leaf_id(x)
p(x) = sigmoid(z(x))
```

**[Kiến thức nền]** Công thức này nghĩa là ghép các câu trả lời thành chỉ số lá rồi cộng điểm lá của từng cây vào margin nền. Cách đánh số bit trong lab là quy ước dạy học; không khẳng định trùng internal leaf index của CatBoost. Công thức Newton lá từ bài 02 giúp nhìn một lần gán điểm; thư viện có leaf estimation và regularization chi tiết hơn.

```text
Tạo Pool với tên categorical và baseline nếu D2
Theo từng vòng: chọn điều kiện chung từng tầng → ước lượng điểm lá
Theo dõi eval_set để dừng nếu cần
Predict Pool apply có baseline; RawFormulaVal là margin tổng
```

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Cây depth 2, câu hỏi tầng0 là `x>0.5`; tầng1 là `flag=1` trên cả hai nhánh. λ=1.5, η=.3 của lab tự đặt, không phải run CatBoost FULL.

| Dòng | x | flag | y | q0 | q1 | q0+2 q1 | v | ηv | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | -3.000000 | 0 | 0.000000 | 0 | 0 | 0 | -0.000000 | -0.000000 | 0.500000 |
| 1 | -2.000000 | 1 | 0.000000 | 0 | 1 | 2 | -0.500000 | -0.150000 | 0.462570 |
| 2 | -1.000000 | 0 | 1.000000 | 0 | 0 | 0 | -0.000000 | -0.000000 | 0.500000 |
| 3 | 0.000000 | 1 | 0.000000 | 0 | 1 | 2 | -0.500000 | -0.150000 | 0.462570 |
| 4 | 1.000000 | 0 | 1.000000 | 1 | 0 | 1 | -0.000000 | -0.000000 | 0.500000 |
| 5 | 2.000000 | 1 | 1.000000 | 1 | 1 | 3 | 0.500000 | 0.150000 | 0.537430 |
| 6 | 3.000000 | 0 | 0.000000 | 1 | 0 | 1 | -0.000000 | -0.000000 | 0.500000 |
| 7 | 4.000000 | 1 | 1.000000 | 1 | 1 | 3 | 0.500000 | 0.150000 | 0.537430 |

| Lá | Dòng trong lá | G | H | −G/(H+λ) |
| --- | --- | --- | --- | --- |
| 0 | [0, 2] | 0.000000 | 0.500000 | -0.000000 |
| 1 | [4, 6] | 0.000000 | 0.500000 | -0.000000 |
| 2 | [1, 3] | 1.000000 | 0.500000 | -0.500000 |
| 3 | [5, 7] | -1.000000 | 0.500000 | 0.500000 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Loss từ 0.693147 xuống 0.657052. Lá có tổng gradient bằng không nhận correction bằng không trong mô phỏng này, dù chứa cả hai lớp. Xem `course_math.symmetric_tree`.

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Hai điều kiện split của lab được đặt sẵn để nhìn cấu trúc đối xứng và phép tính leaf; chưa chạy thuật toán chọn split thật của CatBoost. Giá trị lá dùng công thức Newton đơn giản, không giả là toàn bộ leaf estimation của thư viện.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 16, dòng 79–92; [bản đọc](evidence/source_views/V3_code.py).

```python
            p_fit = Pool(X_df.iloc[tr_i[fit_rel]], y_all[tr_i[fit_rel]], cat_features=cat_feats, baseline=m_tr[fit_rel])
            p_es = Pool(X_df.iloc[tr_i[es_rel]], y_all[tr_i[es_rel]], cat_features=cat_feats, baseline=m_tr[es_rel])
            p_va = Pool(X_df.iloc[va_i], cat_features=cat_feats, baseline=m_va)
            p_te = Pool(X_df.iloc[n_train:n_total], cat_features=cat_feats, baseline=m_te)

            cb = CatBoostClassifier(
                iterations=iters, depth=3, learning_rate=0.025, l2_leaf_reg=15.0,
                eval_metric=CAT_EVAL_METRIC, metric_period=m_period, one_hot_max_size=16,
                task_type=CAT_TASK_TYPE, random_seed=sd + fold, verbose=0, allow_writing_files=False,
            )
            cb.fit(p_fit, eval_set=p_es, early_stopping_rounds=150, verbose=False)
            # RawFormulaVal natively includes Pool baseline
            oof_s[va_i] = cb.predict(p_va, prediction_type="RawFormulaVal")
            test_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(CV_SPLITS)
```

| Dòng | Khái niệm |
| --- | --- |
| [Từ repo] 79–82 | Tạo Pool train/es/validation/test với baseline tương ứng; cột categorical chuyển string tại prepare_cat_df. |
| [Từ repo] 84–88 | Khởi tạo model D2; giữ depth 3, nhỏ hơn một cấu trúc cây tùy ý sâu. |
| [Từ repo] 89 | Dừng theo eval_set nội bộ. |
| [Từ repo] 91–92 | RawFormulaVal đã gồm baseline trong Pool; chỉ average, không cộng lại GLM. |

**[Từ repo]** D1 dùng Pool không baseline và thêm random_strength=1.5 ở dòng 39–43 cùng cell.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

**[Từ repo]** Nguồn: V3 cell 16 dòng 16–44, 64–89; V51 cell 11 dòng 73–88; rounds_full.json.

| Tham số | D1 / D2 | Tăng / giảm và lý do |
| --- | --- | --- |
| depth | 3 / 3 | Thêm tầng có thể nhân đôi số lá; giảm làm câu hỏi ít tổ hợp hơn. [Suy luận] Kiểm soát phương sai. |
| iterations | cap 4000 / cap 3000 trong V3; FULL refit3611 /1178 | Tăng ngân sách cộng cây; giảm dễ underfit; phải xét early stopping. |
| learning_rate | .03 / .025 | Tăng bước sửa mạnh hơn; giảm cần thêm cây. |
| l2_leaf_reg | 10 /15 | Tăng hãm leaf values, giảm cho sửa mạnh hơn. [Suy luận] D2 sửa residual nên cần capacity vừa phải. |
| random_strength | D1=1.5; D2 không truyền | Tăng thêm nhiễu cho chọn split theo cơ chế thư viện; không phải dropout neural. Default D2 chưa được pin bằng source. |
| one_hot_max_size | 16 /16 | Tăng ngưỡng có thể đưa nhiều categorical sang one-hot; giảm có thể dùng cách mã hóa khác. Không thêm 16 cột cố định. |
| eval_metric | V3 CAT_EVAL_METRIC từ probe; V51 AUC | Metric dừng/đánh giá; không tự thay loss. D1/D2 không đặt loss_function tường minh. |
| metric_period | V3 FULL25 | Chu kỳ báo/tính metric; tăng thưa hơn. Không phải số vòng cuối. |
| task_type | V3 probe GPU/CPU; V51 USE_GPU quyết định, mặc định CPU | Thiết bị; default phụ thuộc môi trường cần kiểm lại nếu tái lập. |
| random_seed | sd+fold hoặc s+tag | Đổi seed thay ngẫu nhiên; không có hướng lớn/nhỏ tốt hơn. |
| early_stopping_rounds | 150 ở các fit có eval_set | Chờ lâu hơn/ít hơn trước khi dừng. Fit final dùng rounds chốt. |
| verbose, allow_writing_files | 0/False; V51 False/False | Điều khiển log/file phụ, không capacity. |
| thread_count | V51≤4; V3 constructor không truyền | Tài nguyên, không tham số học được. Không hứa source V3 đã giới hạn mọi estimator như notebook mới. |

**[Từ repo]** D1 ba seed, D2 năm seed; không có D2 3 seed artifact riêng dù tên dự phòng xuất hiện trong pool script. Xem kiểm kê §5.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Mục tiêu nhị phân của CatBoost là học xác suất theo nhãn; AUC là metric evaluation ở code. Category handling và cấu trúc symmetric thay cách tìm hàm, không biến mục tiêu thành AUC pairwise. Với D2, baseline đi vào quá trình tính lỗi nên cây sửa phần GLM chưa giải thích tốt.

**[Từ repo]** Không có loss_function='AUC' trong constructor đang xét; không ghi CatBoost trực tiếp tối ưu AUC từ mỗi cây. Nguồn: V3 cell 16 dòng 39–43, 84–88.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Một điều kiện chung mỗi tầng có thể quá hạn chế nếu các nhánh cần câu hỏi rất khác nhau. Ngược lại, tăng depth nhanh làm nhiều lá thiếu quan sát. Baseline sai thang, sai thứ tự hoặc cộng hai lần cũng tạo lỗi lớn dù CatBoost fit không báo exception.

**[Từ repo]** D2 pilot V5.1 là `[1553,63,31,1154,1071]`, median 1071 rồi round×1.10=1178. Dao động 31–1553 vòng là bằng chứng độ nhạy trong run ấy. Không dùng nó làm bằng chứng nhân quả D2 gây gap public/private. Nguồn: rounds_5 fold.csv và rounds_full.json.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Phiên bản | CatBoost |
| --- | --- |
| [Từ repo] V1 | Không tham gia predictor ba họ của V1. |
| [Từ repo] V3 D1 | Cây độc lập ba seed; giữ để phối. |
| [Từ repo] V3 D2 | Cây GLM-baseline năm seed; giữ. |
| [Từ repo] V5.1 | Refit D1/D2 toàn train, chốt vòng trước; seed policy giữ. |

**[Từ repo]** Nguồn: V1 cells13–17; V3 cell 16/18; V51 cell 13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Đối xứng là các lá cùng giá trị.” Chỉ điều kiện split mỗi tầng được dùng chung.
- **[Từ repo]** “CatBoost trong repo chắc chắn Ordered boosting.” Source không đặt boosting_type; không kết luận từ tên thư viện.
- **[Kiến thức nền]** “Category dưới ngưỡng one-hot luôn dùng target statistics.” Cách xử lý tùy ngưỡng và cấu hình.
- **[Từ repo]** “D2 cần cộng GLM sau RawFormulaVal.” Source Pool baseline đã có trong margin output.
- **[Kiến thức nền]** “AUC riêng thấp thì ensemble weight phải bằng không.” Đóng góp còn phụ thuộc sai số tương đối với các thành viên khác.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao symmetric trees có thể bổ sung cho LightGBM? Đáp: chúng hạn chế phân vùng khác nhau nên các cặp lỗi có thể khác; phải kiểm bằng OOF/ablation, không chỉ nói diversity.

**[Từ repo]** Hỏi: D1 dùng các input nào? Đáp: design_df 69 cột, năm raw categorical chuyển string, không baseline; D2 thêm baseline ngoài ma trận feature qua Pool. Nguồn: V3 cell 12/16.

**[Kiến thức nền]** Hỏi: Nếu bỏ baseline lúc predict D2? Đáp: điểm apply không còn tương ứng điểm mà loss lúc fit dùng; phải truyền đúng baseline theo hợp đồng API, không trộn lẫn raw và probability.
