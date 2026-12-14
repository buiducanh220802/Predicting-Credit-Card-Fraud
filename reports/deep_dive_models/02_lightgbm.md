# 02. LightGBM: cây nhỏ học nối tiếp và GLM offset

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** LightGBM cộng nhiều cây nhỏ, mỗi cây phân vùng những giao dịch còn cần sửa điểm rủi ro, và chọn lá đáng tách tiếp theo để giảm loss.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Một mô hình cộng như GLM có thể cần ta viết sẵn nhiều tương tác. Cây tự hỏi các điều kiện nối tiếp, chẳng hạn rủi ro merchant cao rồi CVV bất thường, để chia các nhóm có cách sửa khác nhau. Một cây sâu dễ nhớ quá nhiều trường hợp; boosting cho phép cộng nhiều cây nông với bước sửa nhỏ.

**[Từ repo]** B2/B3 học độc lập; B5/B6 bắt đầu từ GLM margin. Các cột cây V3 là 69 feature, gồm raw và encoding chứ không phải 10 prediction ensemble. Nguồn: V3 cell 12 dòng 9–59, 62–137.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Hình dung một nhân viên kiểm tra danh sách giao dịch theo từng nhóm. Lần đầu họ sửa nhóm dễ thấy nhất; lần tiếp theo sửa phần danh sách còn sai nhiều nhất. Leaf-wise giống quyết định tập trung vào nhóm có ích nhất để chia tiếp, thay vì bắt buộc chia mọi nhóm ở cùng một tầng. Giới hạn: cây tối ưu một tiêu chí số trong dữ liệu, không hiểu ý nghĩa gian lận và không có khả năng suy luận nguyên nhân.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bước 1: cây quyết định chia theo điều kiện rồi gán một điểm cho mỗi lá, tức nhóm cuối. Bước 2: một cây có thể quá thô, nên cộng thêm cây sửa lỗi hiện tại. Bước 3: đối với xác suất, lỗi cần sửa tính trên margin bằng gradient của log loss, không chỉ đếm số dòng đoán nhãn sai. Gradient là đạo hàm bậc nhất: hướng loss tăng khi đổi margin; Hessian ở bài này là đạo hàm bậc hai: độ cong theo margin. Bước 4: hãm giá trị lá và bước học để tránh sửa quá mạnh. Bước 5: histogram gom giá trị thành bin để tìm split nhanh hơn; leaf-wise ưu tiên lá có gain lớn nhất.

**[Kiến thức nền]** Bin là một khoảng giá trị; histogram lưu tổng gradient/Hessian theo bin. Gain là mức giảm mục tiêu xấp xỉ khi thay một lá bằng hai lá. LightGBM vẫn tăng cây theo leaf-wise khi có max_depth. Hai giới hạn num_leaves và max_depth cùng ràng buộc cấu trúc. [Tài liệu Features chính thức](https://lightgbm.readthedocs.io/en/stable/Features.html).

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: “nhiều cây” không đồng nghĩa “mỗi cây sâu”; trong dự án các cây chỉ có vài lá.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Mô phỏng nhị phân dùng p=sigmoid(z), nhãn y và regularization λ:

```text
g_i = p_i-y_i; h_i = p_i(1-p_i)
G_leaf = Σ_i∈leaf g_i; H_leaf = Σ_i∈leaf h_i
v_leaf = -G_leaf/(H_leaf+λ)
gain = 1/2 [G_L²/(H_L+λ)+G_R²/(H_R+λ)-G_parent²/(H_parent+λ)]
z_new = z_old + η v_leaf(x)
```

**[Kiến thức nền]** Công thức này nghĩa là gom sai lệch có dấu và độ cong trong một nhóm, tìm mức sửa có phạt, chọn cách chia nhóm làm lợi nhất rồi chỉ áp một phần η của mức sửa. Đây là công thức Newton leaf đơn giản để học cơ chế; cấu hình/lựa chọn của thư viện còn có ràng buộc số dòng, bin, sampling và các chi tiết khác.

```text
Khởi tạo z hoặc dùng GLM offset
Lặp: tính g,h → quét split → tách lá tốt nhất còn hợp lệ
     gán v cho các lá → cộng ηv vào z → theo dõi validation nếu có
Dự đoán: đi qua từng cây → cộng score; với offset cộng nền đúng một lần
```

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dùng tám dòng bài 01, z ban đầu 0, λ=1 và η=0.3 để dễ nhìn thay đổi; đây không phải min_child_samples/learning_rate của FULL. Tất cả ngưỡng được quét:

| Ngưỡng x≤ | G trái | H trái | G phải | H phải | Gain |
| --- | --- | --- | --- | --- | --- |
| -2.500000 | 0.500000 | 0.250000 | -0.500000 | 1.750000 | 0.145455 |
| -1.500000 | 1.000000 | 0.500000 | -1.000000 | 1.500000 | 0.533333 |
| -0.500000 | 0.500000 | 0.750000 | -0.500000 | 1.250000 | 0.126984 |
| 0.500000 | 1.000000 | 1.000000 | -1.000000 | 1.000000 | 0.500000 |
| 1.500000 | 0.500000 | 1.250000 | -0.500000 | 0.750000 | 0.126984 |
| 2.500000 | 0.000000 | 1.500000 | 0.000000 | 0.500000 | 0.000000 |
| 3.500000 | 0.500000 | 1.750000 | -0.500000 | 0.250000 | 0.145455 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Split đầu chọn −1.5: lá trái có G=1, H=0.5 nên v=−1/1.5=−0.666667; lá phải v=0.4. Lần tách tiếp ưu tiên một lá, cuối cùng có ba lá như bảng đầu ra.

| Dòng | x | y | g | h | v lá cuối | ηv | p mới |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | -3.000000 | 0.000000 | 0.500000 | 0.250000 | -0.666667 | -0.200000 | 0.450166 |
| 1 | -2.000000 | 0.000000 | 0.500000 | 0.250000 | -0.666667 | -0.200000 | 0.450166 |
| 2 | -1.000000 | 1.000000 | -0.500000 | 0.250000 | -0.000000 | -0.000000 | 0.500000 |
| 3 | 0.000000 | 0.000000 | 0.500000 | 0.250000 | -0.000000 | -0.000000 | 0.500000 |
| 4 | 1.000000 | 1.000000 | -0.500000 | 0.250000 | 0.500000 | 0.150000 | 0.537430 |
| 5 | 2.000000 | 1.000000 | -0.500000 | 0.250000 | 0.500000 | 0.150000 | 0.537430 |
| 6 | 3.000000 | 0.000000 | 0.500000 | 0.250000 | 0.500000 | 0.150000 | 0.537430 |
| 7 | 4.000000 | 1.000000 | -0.500000 | 0.250000 | 0.500000 | 0.150000 | 0.537430 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Loss trước 0.693147, sau 0.652050. `course_math.trees()` còn lưu ids, G, H từng lá; người học có thể cộng lại đúng các dòng. Một lần giảm toy loss không xác nhận AUC cuộc thi tăng.

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ở bước tăng từ hai lên ba lá, tách lá phải tại x≤0.500000; gain=0.050000. Hai lá con có (G, H)=(0.000000, 0.500000) và (-1.000000, 1.000000). Đây là tách bên trong cùng một cây, chưa phải thêm vòng boosting mới. Ba lá cuối:

| Rows | G | H | v |
| --- | --- | --- | --- |
| [0, 1] | 1.000000 | 0.500000 | -0.666667 |
| [2, 3] | 0.000000 | 0.500000 | -0.000000 |
| [4, 5, 6, 7] | -1.000000 | 1.000000 | 0.500000 |

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 12, dòng 114–125; [bản đọc](evidence/source_views/V3_code.py).

```python
            d_fit = lgb.Dataset(X_df.iloc[tr_i[fit_rel]], label=y_all[tr_i[fit_rel]], init_score=m_tr[fit_rel], free_raw_data=False)
            d_es = lgb.Dataset(X_df.iloc[tr_i[es_rel]], label=y_all[tr_i[es_rel]], init_score=m_tr[es_rel], reference=d_fit, free_raw_data=False)
            lp = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.025,
                "num_leaves": 4, "max_depth": 2, "min_child_samples": 100,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
                "reg_lambda": 5.0, "seed": sd + fold, "n_jobs": CONFIG["N_JOBS"], "verbose": -1,
            }
            gbm = lgb.train(lp, d_fit, num_boost_round=max_rnd, valid_sets=[d_es], callbacks=[lgb.early_stopping(150, verbose=False)])
            # LightGBM predict(..., raw_score=True) returns residuals ONLY -> add m_va/m_te
            oof_s[va_i] = m_va + gbm.predict(X_df.iloc[va_i], num_iteration=gbm.best_iteration, raw_score=True)
            test_s += (m_te + gbm.predict(X_df.iloc[n_train:n_total], num_iteration=gbm.best_iteration, raw_score=True)) / len(CV_SPLITS)
```

| Nhóm dòng | Ánh xạ |
| --- | --- |
| [Từ repo] 114–115 | Dataset có nhãn gốc và init_score GLM; không đổi nhãn thành residual. |
| [Từ repo] 117 | Loss binary và metric AUC là hai chức năng khác nhau. |
| [Từ repo] 118–120 | Giới hạn capacity, sampling, penalty, seed và CPU threads. |
| [Từ repo] 122 | Chọn best_iteration theo validation nội bộ; không dùng outer validation ở đây. |
| [Từ repo] 124–125 | Prediction raw của residual tree được cộng m_va/m_te thủ công. |

**[Từ repo]** Với B2/B3, dòng 79–82 của cùng cell dùng LGBMClassifier và predict_proba, nên output là probability. B5/B6 cùng nhận margin nhưng trung bình tập seed khác nhau ở dòng 131–137.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

**[Từ repo]** Các giá trị FULL được truyền trong V1 cell 15; V3 cell 12; V51 cell 11 dòng 34–53. Giá trị B0/B1/B4 ở exp_b_lgb.py dòng 168–228.

| Tham số | V1 / B2 / B3 / B5–B6 | Tăng lên / giảm xuống | Giải thích chọn |
| --- | --- | --- | --- |
| max_depth | 2 / 2 / 2 / 2 | Sâu hơn cho nhiều tổ hợp; nông hơn hạn chế tương tác. | [Suy luận] Hạn chế phương sai. |
| num_leaves | 4 / 3 / 4 / 4 | Nhiều lá chia nhóm chi tiết hơn; ít lá làm thô hơn. | [Từ repo] B2/B3 giữ hai topology khác nhau. |
| n_estimators hoặc cap | 2000 / 2800 / 2200 / cap 3000 | Thêm vòng có thêm cơ hội sửa và overfit; giảm có thể underfit. | [Từ repo] Offset có early stopping 150; V5.1 chốt 376 vòng. |
| learning_rate | .03 / .03 / .03 / .025 | Tăng mỗi lần sửa mạnh hơn; giảm thường cần thêm cây. | [Suy luận] Ghép với số vòng và regularization. |
| subsample, subsample_freq | .8 và 1 ở cả bốn | Tăng tỷ lệ thấy nhiều dòng hơn mỗi lượt; giảm tăng nhiễu lấy mẫu. freq điều khiển chu kỳ, không phải tỷ lệ. | [Suy luận] Đa dạng hóa và giảm phương sai. |
| colsample_bytree | .8 / .70 / .75 / .55 | Tăng thấy nhiều cột mỗi cây; giảm thêm randomization nhưng có thể bỏ lỡ cột mạnh. | [Suy luận] Các TE tương quan cần capacity có kiểm soát. |
| min_child_samples | 50 / 80 / 60 / 100 | Tăng làm khó tạo lá nhỏ; giảm cho nhóm hiếm, dễ nhiễu. | [Suy luận] Nhãn fraud hiếm khiến lá nhỏ kém ổn định. |
| reg_lambda | V1 không truyền / 2 / 1 / 5 | Tăng co giá trị lá; giảm cho sửa mạnh. | [Suy luận] Offset chỉ cần sửa phần còn lại. |
| objective, metric | Offset/FULL: binary, auc | Lựa chọn loại, không tăng/giảm. BCE để fit, AUC để dừng/đánh giá. | [Từ repo] V5.1 refit không chạy lambdarank. |
| seed và threads | V1 random_state=42+fold, n_jobs=−1; V3 sd+fold, n_jobs=6; V51 seed=s+tag, num_threads≤4 | Seed khác thay sampling; thêm thread không có nghĩa capacity lớn hơn. | [Từ repo] Đây là source gốc, không được thực thi training local. |
| verbose/verbosity | −1 | Điều khiển log, không điều khiển học. | [Từ repo] Giá trị tường minh trong source. |

**[Từ repo]** B0/B1 dùng 2.200 cây, depth 2/leaves4, lr .03, subsample .8/freq1, colsample .8, min_child50, seed 42; khác V1 ở số vòng. B4 dùng depth 3/leaves6, 1.800 cây, lr .025, colsample .55, min_child180, reg_alpha2, reg_lambda10. Vì B4 đổi nhiều tham số cùng lúc, không quy mọi chênh lệch B4–B2 riêng cho depth. `reg_alpha` phạt L1; tăng có thể triệt mức sửa nhỏ mạnh hơn. Nguồn: exp_b_lgb.py dòng 168–228.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Binary loss học xác suất từng dòng; AUC xét cặp khác nhãn. Đặt `metric='auc'` không thay objective binary. Early stopping chọn một chiều dài chuỗi cây theo đường AUC validation, trong khi từng cây vẫn học gradient của binary loss.

**[Từ repo]** V3 B2/B3 không early stop trong hàm standalone; B5/B6 dùng inner 90/10 để dừng. V5.1 fit cuối toàn train với rounds cố định; pilot chọn số vòng trước. Nguồn: V3 cell 12 dòng 74–82, 111–125; V51 cell 13 dòng 4–17.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Cây quá nhiều lá có thể tách nhóm chỉ có vài fraud. Quá ít lá hoặc quá nhiều regularization có thể không sửa được tương tác. Shift của exact/TE làm các khoảng rủi ro học ở train bớt phù hợp. Với offset, quên cộng m hoặc cộng m hai lần là lỗi thang dự đoán, không phải kết luận thuật toán kém.

**[Từ repo]** B4 có OOF lịch sử 0.9503099; B2 0.9506693. Report gọi B4 overfit, nhưng cấu hình B4 khác nhiều yếu tố; bằng chứng là kết quả cả recipe ấy. B6 pilot V5.1 dao động 242–958 vòng trong rounds_5 fold.csv, cho thấy độ nhạy chọn vòng ở các split đã lưu.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Mốc | Thay đổi |
| --- | --- |
| [Từ repo] V1 | Một LGB depth 2/leaves4 trên raw+TE. |
| [Từ repo] B0/B1 | Thử recipe feature E5.1 e rồi lead2/cents/bool6 bit; quyết định cuối chỉ giữ nhóm lead2 bổ sung. |
| [Từ repo] B2/B3 | Hai cây độc lập 3/4 lá, năm seed; cùng feature final. |
| [Từ repo] B5/B6 | Cây offset GLM, trung bình ba/năm seed dùng chung fit. |
| [Từ repo] V5.1 | Refit toàn train; B2/B3 giữ rounds; offset dùng 376 vòng sau pilot. |

**[Từ repo]** Nguồn: V1 cell 15; V3 cell 12; exp_b_lgb.py; V51 cells 11–13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “max_depth=2 thì bắt buộc có bốn lá.” Cây có thể có ít hơn; num_leaves=3 còn giới hạn thêm.
- **[Từ repo]** “B5 là model fit độc lập B6.” Notebook cuối lấy cùng prediction ba seed của B6.
- **[Kiến thức nền]** “Metric AUC nghĩa là gradient AUC.” Gradient phụ thuộc objective.
- **[Từ repo]** “LightGBM raw_score residual đã chứa init_score apply.” Code phải cộng margin apply thủ công.
- **[Kiến thức nền]** “Năm seed là năm dữ liệu độc lập.” Chúng dùng cùng các dòng/nhãn với ngẫu nhiên khác nhau.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao chỉ ba lá vẫn hữu ích? Đáp: mỗi cây chỉ cần sửa một vài nhóm; nhiều vòng cộng các sửa nhỏ, trong khi TE đã mang thông tin nhóm.

**[Từ repo]** Hỏi: B5 có thể giữ cùng B6 dù trùng seed không? Đáp: predictor trung bình ba và năm seed khác nhau; source và log cho thấy cả hai được giữ. Nhưng phải đo đóng góp bằng ablation phù hợp, không coi chúng độc lập.

**[Kiến thức nền]** Hỏi: Bỏ offset có giữ nguyên model cây không? Đáp: không. Gradient và Hessian lúc train thay đổi, nên split và leaf thay đổi; chỉ trừ GLM margin khỏi output không tương đương train cây không offset.
