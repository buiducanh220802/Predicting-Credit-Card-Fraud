# 07. Rank blend, probability blend và averaging

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13) · [14. Đầu vào chính xác và phạm vi nhãn](#s14) · [15. Mô phỏng trọn một lần chạy](#s15).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Blend phối nhiều ý kiến dự đoán trên một thang đã xác định; đổi thang hoặc đổi thứ tự lấy trung bình có thể đổi thứ hạng cuối.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Model khác nhau có thể cùng xếp rủi ro tốt nhưng có độ tự tin rất khác. Lấy trung bình probability dùng cả thứ hạng và độ tự tin; lấy trung bình rank bỏ phần lớn thông tin khoảng cách score. Averaging qua seed cố giảm biến thiên của một recipe, còn ensemble nhiều họ tìm thêm thông tin bổ sung. Không có phép trung bình nào bảo đảm tốt hơn mọi thành viên.

**[Từ repo]** V1 dùng rank blend45/35/20; V3 chuyển sang standardized-logit simplex. B2/B3 vẫn average probability trước khi meta đổi logit; các thành viên còn lại average margin. Nguồn: V1 cell 21/25; V3 cell 8/10/12/14/16/18; V51 cell 6 `matrix`.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Ba giám khảo dùng ba thang điểm khác nhau. Rank blend chỉ hỏi mỗi giám khảo xếp thí sinh thứ mấy; probability blend còn tin vào khoảng cách 0.1 so với 0.9. Chuẩn hóa giống căn đơn vị đo trước khi cộng. Giới hạn: căn thang không tạo độc lập giữa ba ý kiến, và vị trí trong một lô có thể đổi khi thêm thí sinh.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bắt đầu với mean của hai số. Khi đó là probability, mean vẫn trong0–1 nhưng không tự được calibration. Khi là margin, cần sigmoid sau cùng nếu muốn probability. Khi score lệch thang, đổi từng cột thành rank percentile hoặc standardized logit. Sau đó mới chọn weights cố định hay học weights.

**[Kiến thức nền]** Một phép biến đổi tăng đơn điệu giữ AUC của một cột, nhưng có thể thay kết quả khi cột ấy tham gia weighted sum. Ngoài ra `mean(sigmoid(z))` thường khác `sigmoid(mean(z))`, vì sigmoid không tuyến tính. Rank percentile còn phụ thuộc tập các dòng được xếp cùng nhau.

**[Từ repo]** V1 rank test sau khi đã average model qua folds/seeds, không average rank riêng từng seed ngay khi train. Nguồn: V1 cell 17 dòng 77–86; cell 25 dòng 5–10.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Với K thành viên, weight w_j tổng bằng 1:

```text
Probability blend: p = Σ_j w_j p_j
Logit blend: p = sigmoid(Σ_j w_j logit(p_j))
Rank blend: s = Σ_j w_j rank(p_j)/n
```

**[Kiến thức nền]** Công thức này nghĩa là cộng trên ba loại đơn vị khác nhau. Rank s nằm trong0–1 nhưng mang nghĩa vị trí tương đối, không tự là xác suất của nhãn. Rankdata dùng thứ hạng trung bình nếu có hòa.

```text
Đọc prediction → xác minh ID/tập ID/thang → reindex theo sample
Average đúng đơn vị qua seed/fold → đổi thang theo rule
Phối weights → kiểm finite/schema/ID → xuất score hoặc probability đã ghi rõ
```

**[Từ repo]** Blend B của workspace là logit80/20 giữa A và V5.1; không phải rank blend V1 hoặc simplex V3. Nguồn: AGENTS.md; baseline00 cell 4.

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ba cột probability tám dòng; tạm gọi p1=GLM, p2=XGB, p3=LGB để tính V1 rule. Không phải prediction thật của ba model này.

| Dòng | p1 | p2 | p3 | r1/n | r2/n | r3/n | .45 r1+.35 r2+.20 r3 | Mean p | Sigmoid mean logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.100000 | 0.150000 | 0.250000 | 0.125000 | 0.250000 | 0.375000 | 0.218750 | 0.166667 | 0.157518 |
| 1 | 0.200000 | 0.050000 | 0.300000 | 0.250000 | 0.125000 | 0.500000 | 0.256250 | 0.183333 | 0.151099 |
| 2 | 0.400000 | 0.650000 | 0.550000 | 0.500000 | 0.625000 | 0.625000 | 0.568750 | 0.533333 | 0.534466 |
| 3 | 0.300000 | 0.200000 | 0.150000 | 0.375000 | 0.375000 | 0.125000 | 0.325000 | 0.216667 | 0.210364 |
| 4 | 0.800000 | 0.750000 | 0.600000 | 0.875000 | 0.750000 | 0.750000 | 0.806250 | 0.716667 | 0.723813 |
| 5 | 0.700000 | 0.850000 | 0.700000 | 0.750000 | 1.000000 | 0.875000 | 0.862500 | 0.750000 | 0.758242 |
| 6 | 0.600000 | 0.450000 | 0.200000 | 0.625000 | 0.500000 | 0.250000 | 0.506250 | 0.416667 | 0.402795 |
| 7 | 0.900000 | 0.800000 | 0.950000 | 1.000000 | 0.875000 | 1.000000 | 0.956250 | 0.883333 | 0.898072 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dòng0 có rank1=.125, rank2=.25, rank3=.375 nên score=.21875. Mean probability=.166667 nhưng sigmoid mean logit=.157518. Các số được tính bằng `course_math.meta`, không được dùng để chọn một công thức thắng cuộc thi.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `V1_Frozen_original.ipynb`, cell 25, dòng 5–12; [bản đọc](evidence/source_views/V1_code.py).

```python
rk_glm_test = rankdata(test_glm) / n_test
rk_lgb_test = rankdata(test_lgb) / n_test
rk_xgb_test = rankdata(test_xgb) / n_test

if "Tri-Model" in SELECTED_MODEL:
    final_test_prediction = w_glm * rk_glm_test + w_xgb * rk_xgb_test + w_lgb * rk_lgb_test
else:
    final_test_prediction = 0.5 * rk_glm_test + 0.5 * rk_lgb_test
```

**[Từ repo]** Dòng5–7 đổi ba vector test đã average thành rank; 9 kiểm selector đã chọn tri-model; 10 cộng đúng ba weights; 12 là fallback. Trước đó cell 21 dòng 15 đặt weights45/35/20. Nguồn V3 đổi thang ở cell 8 dòng 10–17: to_logit nhận array probability thì clip1e-6 rồi logit, array margin giữ nguyên.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Quy tắc | [Từ repo] Giá trị | Tăng / giảm và lý do |
| --- | --- | --- |
| V1 weights | GLM .45, XGB .35, LGB .20 | Tăng một weight phải giảm phần khác nếu giữ tổng1; không bảo đảm tăng AUC. Lý do từng tỷ lệ tối ưu: ⚠️ KHÔNG TÌM THẤY bằng chứng tối ưu toàn cục. |
| V1 fallback | .5 GLM+.5 LGB | Đổi tỷ lệ đổi cách xử lý bất đồng; bộ chọn gate quyết định dùng công thức nào. |
| Seed counts | XGB V1=3; V3/V5.1 đa số5, B5/D1=3 | Thêm seed tăng compute, giảm một phần noise; không thêm dữ liệu độc lập. |
| Fold count | V1/V3=5, seed 42 | Đổi folds thay training size và prediction distribution; không sửa tùy tiện khi so artifact. |
| Rank tie method | rankdata mặc định trong source | Ties nhận rank trung bình; đây là lựa chọn loại, không tăng/giảm. |
| Probability clip meta | 1e-6 | Tăng clip chặn margin tail mạnh hơn, giảm cho tail cực đoan hơn. |
| B benchmark | .80 A+.20 V5.1 trên logit | Mốc đối chứng đã pin, không phải weight học ở đây. |

**[Từ repo]** Nguồn: V1 cells3/21/25; V3 cells3/8/12; V51 cell 4/6/13; AGENTS.md.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Mean/rank blend cố định không tự fit một loss. Nó có thể được chọn bằng AUC, nhưng lựa chọn ấy là một tầng có nhãn cần validation. Đổi logit thành probability đơn điệu giữ thứ tự một score; lấy trung bình nhiều score sau phép đổi không giữ bất biến nói chung.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Blend có thể làm tệ hơn nếu kéo một tín hiệu mạnh về thành viên yếu hoặc đọc nhầm thang. Trộn theo vị trí khi CSV bị xáo ID là lỗi dữ liệu, thường không được phát hiện chỉ bằng việc mọi số đều trong0–1. Các model tương quan cao cũng có thể chỉ lặp một nguồn sai.

**[Từ repo]** Fixture V5.1 smoke đã xáo thứ tự, baseline00 align theo ID rồi mới blend; smoke đã xác nhận output đúng công thức. Đây là kiểm kỹ thuật, không xác nhận tăng AUC vì test không có nhãn. Nguồn: 99_verification_log.md.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Phiên bản | Trộn |
| --- | --- |
| [Từ repo] V1 | Rank của ba predictor average; weights cố định, gate bootstrap. |
| [Từ repo] V3 | Seed/fold averaging ở base, sau đó standardized-logit simplex và Platt. |
| [Từ repo] V5.1 | Seed averaging của full fits; áp meta/calibration từ OOF V3 lên các test vectors mới. |

**[Từ repo]** Nguồn: V1 cell 25; V3 cell 18/20; V51 cell 13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Score0.8 của rank blend là fraud80%.” Nó là tổ hợp vị trí tương đối.
- **[Kiến thức nền]** “Average probability và logit như nhau.” Sigmoid không tuyến tính.
- **[Kiến thức nền]** “AUC bất biến đơn điệu nên mọi cách blend tương đương.” Bất biến áp dụng từng vector cố định.
- **[Từ repo]** “B2/B3 lưu margin như mọi thành viên.” Hai cột đó lưu probability, meta đổi logit sau.
- **[Kiến thức nền]** “5 seeds×5 folds là25 lần validation độc lập.” Các tập train chồng lấp lớn.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Rank blend bỏ thông tin gì? Đáp: độ lớn khoảng cách score bên trong từng predictor, giữ chủ yếu thứ tự.

**[Từ repo]** Hỏi: Vì sao phải biết B2/B3 là probability? Đáp: nếu standardize trực tiếp probability cùng các margin, meta nhận geometry khác recipe; nếu logit các margin âm lại vô nghĩa. Nguồn: V51 cell 6 matrix.

**[Kiến thức nền]** Hỏi: Nếu CSV cùng số dòng nhưng ID đảo thì sao? Đáp: phép cộng theo hàng trộn giao dịch khác nhau; phải kiểm tập ID, uniqueness và reindex theo sample.

<a id="s14"></a>
## 14. Đầu vào chính xác và phạm vi nhãn

**[Từ repo]** V1 rank blend nhận ma trận test `299984×3`: các cột test_glm probability, test_xgb margin, test_lgb probability được đổi rank riêng. Không dùng y test. B benchmark nhận hai cột probability A/V5.1 đã align ID. Những công thức cố định không fit nhãn; selector chọn chúng bằng OOF lại là bước có nhãn. Các cột OOF nền được tạo ngoài dòng train, nhưng lựa chọn rule vẫn có rủi ro reuse OOF.

<a id="s15"></a>
## 15. Mô phỏng trọn một lần chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Đọc bảng tám dòng ở mục6 → tính rank từng cột một lần trên tám dòng → dùng .45/.35/.20 → thu cột v1_rank → nếu gate không qua, dùng .5 rank1+.5 rank3. Với average margin, đổi mỗi p thành logit trước, cộng, rồi sigmoid sau; bảng đã cho output đầy đủ cả tám dòng. [Bài selector](12_selectors_and_rounds.md) chạy trọn gate toy và xuất selected score.
