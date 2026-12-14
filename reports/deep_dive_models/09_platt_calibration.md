# 09. Platt calibration: đổi score thành xác suất

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13) · [14. Đầu vào chính xác và phạm vi nhãn](#s14) · [15. Mô phỏng trọn một lần chạy](#s15).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Platt calibration học một phép đổi affine trên score rồi sigmoid để score có thang xác suất phù hợp hơn, còn slope dương giữ nguyên thứ hạng toán học.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Một ensemble có thể xếp hạng tốt nhưng quá tự tin hoặc quá dè dặt. Score chuẩn hóa còn có đơn vị tùy ý; 0.8 của nó không nghĩa fraud80%. Calibration dùng nhãn của một tập được phép để học quan hệ giữa score và tỷ lệ fraud. Nó không tìm thêm interaction từ raw features và không chữa một thứ tự đã sai nếu chỉ dùng mapping đơn điệu.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Một nhiệt kế có thể đọc đúng thứ tự nóng/lạnh nhưng lệch mốc và độ nhạy. Ta chỉnh offset và scale. Giới hạn: Platt dùng dạng sigmoid của một đường thẳng; nếu quan hệ score→risk có hình phức tạp hoặc đổi trên test, chỉnh hai tham số có thể không đủ.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bắt đầu từ một score u. Thêm hệ số a để co/giãn thang, intercept b để đổi mức nền, sau đó sigmoid. Học a, b bằng logistic loss. Kiểm dấu a: nếu a>0, u lớn hơn luôn cho probability lớn hơn trong toán học. Nếu a<0 thứ tự đảo. Trong số học máy, clipping/làm tròn/sigmoid bão hòa vẫn có thể tạo ties, nên phải kiểm output thực tế.

**[Từ repo]** Calibration source fit logistic không đặt constraint a>0 trong optimizer; sau fit mới assert slope dương. Đây khác bounds của a trong optimizer simplex. Nguồn: V3 cell 20 dòng 5–10; V51 cell 6 dòng 194–197.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Với score u_i và nhãn y_i:

```text
q_i=a_cal u_i+b_cal; p_i=sigmoid(q_i)
L_cal=mean[log(1+exp(q_i))-y_i q_i]+penalty(a_cal)
gradient_a=mean[(p_i-y_i)u_i]+gradient_penalty
gradient_b=mean[p_i-y_i]
```

**[Kiến thức nền]** Công thức này nghĩa là fit logistic với đúng một cột input là score ensemble. a_cal, b_cal khác a, b tạm trong việc chọn simplex weights. Nếu slope dương và không sinh ties mới, AUC của u và q giống nhau.

```text
Nhận score OOF có nguồn gốc rõ → fit logistic một cột với y
Kiểm slope dương → predict_proba cho score test cùng quy tắc
Đánh giá calibration trên heldout khác nếu muốn kết luận chất lượng xác suất
```

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Lấy u từ bài 08, fit 6 dòng bằng gradient descent200 bước, λtoy=.02 và bước học .2. λ này không được coi tương đương C=10 của sklearn.

| Bước trước update | a | b | Gradient a | Gradient b | BCE chưa penalty |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.000000 | 0.000000 | -0.236633 | -0.001491 | 0.334973 |
| 1 | 1.047327 | 0.000298 | -0.227343 | -0.001605 | 0.323026 |
| 199 | 2.839225 | 0.085838 | -0.005540 | -0.000998 | 0.078275 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Sau update cuối a=2.840332, b=0.086038; output tám dòng:

| Dòng | Vai trò | y | u | p sau Platt |
| --- | --- | --- | --- | --- |
| 0 | fit | 0.000000 | -0.782041 | 0.105721 |
| 1 | fit | 0.000000 | -1.020240 | 0.056691 |
| 2 | fit | 1.000000 | 0.624990 | 0.865439 |
| 3 | fit | 0.000000 | -1.010897 | 0.058127 |
| 4 | fit | 1.000000 | 0.880050 | 0.929934 |
| 5 | fit | 1.000000 | 1.308138 | 0.978153 |
| 6 | apply | 0.000000 | -0.463698 | 0.226003 |
| 7 | apply | 1.000000 | 2.308046 | 0.998697 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Lab kiểm rank(u)=rank(p) trên tám dòng. Nhãn hai dòng apply không dùng fit; loss training ở trên vẫn không phải đánh giá heldout calibration.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V3_Research_archived_as_V2_original.ipynb`, cell 20, dòng 5–20; [bản đọc](evidence/source_views/V3_code.py).

```python
# Strictly monotonic 1D Platt logit calibration mapping onto true log-odds scale
platt = LogisticRegression(C=10.0, max_iter=1000)
platt.fit(V3_RAW_OOF.reshape(-1, 1), y_all)
PLATT_COEF = float(platt.coef_[0, 0])
PLATT_INTERCEPT = float(platt.intercept_[0])
assert PLATT_COEF > 0.0, f"Expected positive Platt slope, got {PLATT_COEF}"

V3_CAL_OOF_LOGIT = PLATT_COEF * V3_RAW_OOF + PLATT_INTERCEPT
V3_CAL_TEST_LOGIT = PLATT_COEF * V3_RAW_TEST + PLATT_INTERCEPT
V3_CAL_OOF_PROB = expit(V3_CAL_OOF_LOGIT)
V3_CAL_TEST_PROB = expit(V3_CAL_TEST_LOGIT)

assert abs(roc_auc_score(y_all, V3_CAL_OOF_LOGIT) - V3_RAW_AUC) < 1e-12
v3_logloss = float(log_loss(y_all, np.clip(V3_CAL_OOF_PROB, 1e-7, 1.0 - 1e-7)))
v3_pr_auc = float(average_precision_score(y_all, V3_CAL_OOF_PROB))
v3_brier = float(brier_score_loss(y_all, V3_CAL_OOF_PROB))
```

| Dòng | Khái niệm |
| --- | --- |
| [Từ repo] 6–7 | Logistic một input: reshape score thành n×1 và fit bằng toàn nhãn OOF. |
| [Từ repo] 8–10 | Lấy slope/intercept và kiểm slope dương. |
| [Từ repo] 12–15 | Chuyển cả OOF/test qua cùng mapping. |
| [Từ repo] 17 | Kiểm AUC trên calibrated logit không đổi so raw score. |
| [Từ repo] 18–20 | Tính metric xác suất trên chính các OOF dùng fit Platt, nên chưa là kiểm heldout của calibration. |

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Tham số/đại lượng | [Từ repo] Giá trị | Tăng / giảm và diễn giải |
| --- | --- | --- |
| C | 10 | Tăng thường giảm phạt slope; giảm hãm slope mạnh hơn. [Suy luận] Cho mapping một cột khá linh hoạt. |
| max_iter | 1000 | Thêm bước để hội tụ; không có thêm feature. |
| slope V3 đã ghi | 2.2387013215821976 | Là hệ số học được, không phải hyperparameter đặt tay. Lớn hơn làm mapping dốc hơn quanh vùng giữa. |
| intercept V3 đã ghi | -6.475622240279092 | Là hệ số học được; tăng nâng probability ở score cố định, giảm hạ. |
| input dimension | 1 | Đúng một score; thêm các raw feature sẽ đổi bài toán calibration thành một mô hình khác. |

**[Từ repo]** Nguồn: V3 cell 20; final_ensemble_summary `platt_coef/platt_intercept`. ⚠️ KHÔNG TÌM THẤY file lưu hệ số Platt riêng của run V5.1; không gán hai số V3 như một kết quả đã xác minh riêng cho V5.1.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Calibration nhắm log loss/xác suất, trong khi ROC-AUC chỉ cần ranking. Với mapping tăng đơn điệu, không có lý do toán học để AUC tự tăng. Log loss hoặc Brier tốt hơn trên tập fit mapping cũng có thể phản ánh fitting; muốn kết luận chất lượng phải chấm trên tập chưa fit mapping đó.

**[Từ repo]** V3 assert AUC calibrated logit không đổi; V51 dùng calibrated(base_oof, refit_test_score). Nguồn: V3 cell 20 dòng 17; V51 cell 13 dòng 34.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Sai score scale, prior test khác train hoặc quan hệ không dạng sigmoid có thể làm calibration kém. Refit base trên nhiều dữ liệu hơn có thể làm độ tự tin thay đổi; Platt học trên score CV không chắc phù hợp score full-refit. Đây là rủi ro cần đo, không phải kết luận refit đã hỏng.

**[Từ repo]** Không có OOF riêng của full-refit policy trong V5.1.zip; do đó chưa có heldout xác nhận phép chuyển này. Không suy từ probability V3/V5.1 trên test sang tăng/giảm AUC test.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Mốc | Calibration |
| --- | --- |
| [Từ repo] V1 | CSV rank blend; không có Platt cuối của predictor này. |
| [Từ repo] V3 | Platt fit trên toàn V3_RAW_OOF và y, xuất probability test. |
| [Từ repo] V5.1 | Học mapping từ OOF V3, apply score test full refit. |

**[Từ repo]** Nguồn: V1 cell 25; V3 cell 20; V51 cell 6/13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Calibration tự tăng AUC.” Mapping đơn điệu giữ thứ tự.
- **[Từ repo]** “Slope được constrain dương trong cal.fit.” Source fit rồi assert.
- **[Kiến thức nền]** “Log loss trên dữ liệu fit cal là heldout.” Chỉ score base OOF chưa làm mapping độc lập.
- **[Từ repo]** “Platt nhận 10 cột.” Nó nhận một score sau simplex.
- **[Kiến thức nền]** “a, b ở simplex chính là a_cal, b_cal.” Hai fit và hai vai trò khác nhau.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Calibration hữu ích gì nếu AUC không đổi? Đáp: giúp diễn giải thang rủi ro, threshold theo chi phí, hoặc cách phối xác suất với predictor khác; chất lượng đó phải được kiểm.

**[Từ repo]** Hỏi: Có dùng test labels để fit không? Đáp: không; mapping fit bằng score OOF train và y train. Nguồn: V3 cell 20 dòng 7; V51 calibrated.

**[Kiến thức nền]** Hỏi: Muốn đánh giá calibration riêng phải làm gì? Đáp: tách một scope validation không dùng fit mapping, hoặc cross-fit calibration trong một protocol phù hợp cả pipeline.

<a id="s14"></a>
## 14. Đầu vào chính xác và phạm vi nhãn

**[Từ repo]** Input thực: `699960×1` score OOF ensemble và nhãn; apply `299984×1` test score. Nó không nhận trực tiếp các cột target-encoding. Score nền không fit chính dòng không có nghĩa mapping fit toàn OOF rồi chấm lại là heldout của mapping.

<a id="s15"></a>
## 15. Mô phỏng trọn một lần chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Chuỗi đầy đủ: bảng P8 ×3 bài 07 → chuẩn hóa/weights bài 08 → u8 → dùng sáu u đầu cùng y để cập nhật a_cal, b_cal → output bảng p8 mục6. Dòng0: u=-0.782041 → q=-2.135219 → p=0.105721. Hai dòng apply được chuyển bằng cùng mapping, không fit lại.
