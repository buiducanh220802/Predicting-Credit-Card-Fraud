# 05. HistGBDT: ứng viên D3 trong nghiên cứu V3

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Từ repo]** D3 là HistGradientBoostingClassifier của sklearn, một họ cây histogram đã thử trong V3 research rồi loại, không phải EBM và không có trong predictor V5.1.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Histogram giảm việc phải xem mọi ngưỡng giá trị liên tục khi tìm split: gom gần nhau vào bin, cộng gradient/Hessian theo bin, quét ranh giới bin. D3 được thử như một cách học cây khác trên cùng representation, không phải thêm nhãn hay feature bên ngoài.

**[Từ repo]** D3 nhận design_df từ V3 tree builder; code định nghĩa ở exp_d_cat_ebm.py dòng 245–277. Tên file có EBM nhưng constructor là HistGradientBoostingClassifier.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Thay vì xem từng hóa đơn riêng khi tìm ranh giới nhóm, ta xếp hóa đơn vào các ngăn khoảng giá trị, rồi cộng số cần sửa trong mỗi ngăn. Quét bốn ngăn dễ hơn quét hàng nghìn giá trị. Giới hạn: gom bin có thể làm mất một ngưỡng tốt nằm bên trong ngăn; binning không bảo đảm chống overfit.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Cây → boosting → gradient/Hessian → bins → quét tổng tích lũy. Từ bài 02, giữ nguyên ý tưởng mức sửa theo lá; chỉ đổi tập ứng viên split sang các biên bin. `max_leaf_nodes` là số lá tối đa; `max_depth` chặn chiều dài đường đi; `min_samples_leaf` ngăn lá quá ít dòng. Early stopping nội bộ lại là một bước chọn số vòng.

**[Kiến thức nền]** HGB của sklearn là implementation riêng, được tài liệu ghi nhận chịu ảnh hưởng từ LightGBM, không phải LightGBM bị đổi tên. [Sklearn histogram boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting).

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: “histogram” mô tả cách tìm split nhanh, không đồng nghĩa mô hình cộng tuyến tính EBM.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Với bin k, lưu `G_k=Σ g_i` và `H_k=Σ h_i`. Ở ranh giới b:

```text
G_L=Σ_(k≤b)G_k; H_L=Σ_(k≤b)H_k
G_R=G_total-G_L; H_R=H_total-H_L
v_L=-G_L/(H_L+λ); v_R=-G_R/(H_R+λ)
```

**[Kiến thức nền]** Công thức này nghĩa là tổng một phía có thể suy ra phía còn lại bằng phép trừ, rồi so lợi ích split. Lab dùng binary Newton leaf đơn giản; không tái cài toàn bộ HGB, categorical splits hoặc stopping của sklearn.

```text
Fit bins từ train → khởi tạo margin → mỗi vòng tạo histogram g,h
Quét biên bin hợp lệ → tạo cây → cộng shrinkage × leaf
Dừng nội bộ nếu metric không cải thiện → predict bằng bins đã fit
```

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám x của bài 01 được chia thành bốn bin, mỗi bin hai dòng.

| Bin | Các dòng | Σg | Σh |
| --- | --- | --- | --- |
| 0 | [0, 1] | 1.000000 | 0.500000 |
| 1 | [2, 3] | 0.000000 | 0.500000 |
| 2 | [4, 5] | -1.000000 | 0.500000 |
| 3 | [6, 7] | 0.000000 | 0.500000 |

| Biên sau bin | Gain | v trái | v phải |
| --- | --- | --- | --- |
| 0 | 0.533333 | -0.666667 | 0.400000 |
| 1 | 0.500000 | -0.500000 | 0.500000 |
| 2 | 0.000000 | -0.000000 | -0.000000 |

| Dòng | Bin | x | y | margin mới | p mới |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | -3.000000 | 0.000000 | -0.200000 | 0.450166 |
| 1 | 0 | -2.000000 | 0.000000 | -0.200000 | 0.450166 |
| 2 | 1 | -1.000000 | 1.000000 | 0.120000 | 0.529964 |
| 3 | 1 | 0.000000 | 0.000000 | 0.120000 | 0.529964 |
| 4 | 2 | 1.000000 | 1.000000 | 0.120000 | 0.529964 |
| 5 | 2 | 2.000000 | 1.000000 | 0.120000 | 0.529964 |
| 6 | 3 | 3.000000 | 0.000000 | 0.120000 | 0.529964 |
| 7 | 3 | 4.000000 | 1.000000 | 0.120000 | 0.529964 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dùng λ=1, η=.3 tự đặt; loss sau stump = 0.655744. Không mang min_samples_leaf80 của D3 áp vào tám dòng rồi nói đã fit được D3.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `research_v3.zip!research_v3/scripts/exp_d_cat_ebm.py`, dòng 262–270; [bản đọc](evidence/source_views/exp_d_cat_ebm.py).

```python
            hgb = HistGradientBoostingClassifier(
                max_iter=1500, learning_rate=0.03, max_leaf_nodes=4, max_depth=2,
                min_samples_leaf=80, l2_regularization=5.0, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=50, categorical_features=cat_cols,
                random_state=sd + fold,
            )
            hgb.fit(X_df.iloc[tr_i], y_all[tr_i])
            oof_s[va_i] = hgb.decision_function(X_df.iloc[va_i])
            test_s += hgb.decision_function(X_df.iloc[n_train:n_total]) / len(ctx["cv_splits"])
```

**[Từ repo]** Dòng262–267 cấu hình capacity/stopping và categorical; 268 fit outer train; 269 gán score ngoài fold; 270 average test qua folds. Dòng257–275 lặp ba seed rồi average margin. Bản lab chỉ mô phỏng phép tính histogram, không import và chạy constructor này.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Tham số | [Từ repo] Giá trị D3 | Tăng / giảm; lý do khả dĩ |
| --- | --- | --- |
| max_iter, learning_rate | 1500, .03 | Thêm vòng hoặc tăng bước sửa mạnh hơn; giảm có thể underfit. [Suy luận] Nhiều cây nhỏ có kiểm soát. |
| max_leaf_nodes, max_depth | 4, 2 | Tăng cho nhiều phân vùng; giảm hạn chế tương tác. |
| min_samples_leaf | 80 | Tăng loại các nhóm nhỏ; giảm bắt tín hiệu hiếm nhưng tăng noise. |
| l2_regularization | 5 | Tăng co leaf, giảm cho sửa mạnh hơn. |
| early_stopping | True | Bật chọn số vòng nội bộ; tắt dùng đủ ngân sách. |
| validation_fraction | .1 | Tăng giữ nhiều dòng cho stopping, ít dòng trực tiếp fit; giảm ngược lại. |
| n_iter_no_change | 50 | Tăng chờ dài hơn; giảm dễ dừng vì biến thiên. |
| categorical_features | năm tên raw categorical | Danh sách loại cột, không phải thông số số lượng lá. |
| random_state, seeds | sd+fold; 7, 42, 2026 | Thay ngẫu nhiên; không có hướng seed lớn tốt hơn. |

**[Từ repo]** Nguồn: script dòng 250–277. `max_bins`, `loss` và các default khác không được truyền tường minh; ⚠️ KHÔNG TÌM THẤY pin default của environment D3 trong riêng đoạn code này.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Đây vẫn là classifier boosting nhị phân: bins thay việc tìm split, không đổi tiêu chí thành ROC-AUC. Kết quả AUC được tính khi evaluate_and_save sau prediction; không thể kết luận “histogram tối ưu AUC” từ một dòng log metric.

**[Từ repo]** Metadata output gọi `decision_function_logits`; đây là thang margin để đưa vào ứng viên meta, không phải probability. Nguồn: script dòng 269–277.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Bin quá thô bỏ lỡ ranh giới quan trọng; bin quá mịn cộng với cây lớn có thể bám noise. Giới hạn lá lớn và stopping có thể underfit. Categorical conversion hoặc shape sai làm implementation thất bại trước khi có metric.

**[Từ repo]** D3 OOF lịch sử0.9501814; report ghi loại khỏi ensemble vì removal tăng khoảng0.000002. Đó là marginal selection trên pool đã thử, không chứng minh D3 vô dụng ở dữ liệu khác. Nguồn: experiments.jsonl dòng 17; FINAL_RESEARCH_REPORT §5.2.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Mốc | Trạng thái |
| --- | --- |
| [Từ repo] V1 | Không có D3 trong ba họ predictor. |
| [Từ repo] V3 research | Có source và checkpoint D3, ba seed. |
| [Từ repo] V3 final | Không có D3 trong MEMBERS. |
| [Từ repo] V5.1 | Không refit D3; có chữ EBM ở nhánh dùng chung khác nhưng TASK refit không chạy. |

**[Từ repo]** Nguồn: V1 cells13–17; exp_d_cat_ebm.py; V3 cell 18; V51 cell 4/16.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Từ repo]** “D3 là EBM vì tên script.” Constructor xác định nó là HistGradientBoostingClassifier.
- **[Kiến thức nền]** “Có histogram nghĩa là giống hệt LightGBM.” Đó chỉ là một thành phần của thuật toán.
- **[Từ repo]** “Đã thử thì final phải có.” D3 không nằm trong MEMBERS.
- **[Kiến thức nền]** “Một bin chỉ chứa một nhãn.” Bin chứa các dòng theo feature, có thể cả hai lớp.
- **[Kiến thức nền]** “Binning làm train/test cùng phân phối.” Nó không có bảo đảm ấy.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao cộng histogram nhanh? Đáp: quét tổng theo số bin thay vì mọi giá trị độc nhất, và dùng tổng toàn trừ phía trái để lấy phía phải.

**[Từ repo]** Hỏi: Vì sao vẫn phải dạy D3? Đáp: nó là ứng viên có code/log trên luồng nghiên cứu V3, và là chỗ tên file dễ dẫn tới giải thích nhầm EBM.

**[Kiến thức nền]** Hỏi: Bỏ một model giúp AUC có chứng minh model đó overfit không? Đáp: chưa đủ; nó có thể không bổ sung trong pool hoặc khác thang. Cần validation và ablation phù hợp để tách nguyên nhân.
