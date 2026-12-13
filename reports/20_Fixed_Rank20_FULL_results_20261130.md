# NB20 FULL — rank80/20 bị loại, bước tiếp theo là kiểm tra NB21

Đã kiểm ZIP người dùng đưa về ngày30/11/2026. **Không khuyến nghị submit `submission_h20_global_rank20.csv` ở cấu hình này.** AUC OOF giảm và cả ba folds đều giảm; tính lại độc lập khớp quyết định **REJECT** của notebook. Giữ Experimental gốc Public0,95237. Người dùng chưa cung cấp Public của NB20; không suy điểm Public từ OOF.

## Kết quả chính

Control là phương pháp Experimental penalty160 đã train ở NB19, được dùng lại. Candidate chỉ thay cách phối: `.8*midrank(control)+.2*midrank(offset-XGB V2)`, rồi map về thang xác suất control. Offset-XGB đã là một nhánh trong ensemble; NB20 tăng ưu tiên thứ hạng của nhánh đó, không thêm nguồn thông tin mới. Không có fit mới hoặc LLM.

| Metric | Control160 dùng lại từ NB19 | NB20 global rank20 | Delta |
|---|---:|---:|---:|
| Pooled ROC-AUC | 0,950874787600 | 0,950860284044 | −0,000014503555 |
| LogLoss | 0,044088765364 | 0,044090107525 | +0,000001342161 |
| Average precision | 0,533926132381 | 0,533953084427 | +0,000026952046 |
| Brier | 0,010691035077 | 0,010690328393 | −0,000000706684 |

AP/Brier tốt hơn không đủ để chọn candidate khi metric chính của cuộc thi là ROC-AUC và AUC giảm. Cải thiện chất lượng xác suất hoặc một vùng đầu bảng không đồng nghĩa cải thiện mọi cặp fraud/non-fraud.

Một ppm AUC =0,000001. Pooled delta **−14,503555ppm**, macro delta **−14,952490ppm**.

| Fold | Số dòng / fraud | Control AUC | Candidate AUC | Delta ppm |
|---|---:|---:|---:|---:|
| 0 | 233320 /3896 | 0,952539615146 | 0,952518375789 | −21,239357 |
| 1 | 233320 /3896 | 0,950282076608 | 0,950279666770 | −2,409838 |
| 2 | 233320 /3897 | 0,949822725325 | 0,949801517050 | −21,208274 |

Gate đã đăng ký không thay đổi: pooled≥10ppm,macro≥5ppm,≥2fold dương,worstfold≥−25ppm,deltaLL≤2e−6,deltaAP≥−1e−4. Pooled/macro/positive-folds FAIL; các điều kiện còn lại PASS. Delta âm và3/3fold âm đủ điều kiện REJECT. Không dò tiếp các tỷ lệ5/10/15/25% sau khi nhìn kết quả này rồi chọn theo OOF/Public.

Khoảng tin cậy paired xấp xỉ95%: [−35,861723;+6,854613]ppm. Đây là khoảng có điều kiện trên prediction đã fit, còn chứa0; không kết luận rank blend luôn có hại ở mọi lần train. Quyết định loại cấu hình hiện tại đến từ gate định trước. Nhãn validation đã được xem qua nhiều lượt, không phải kiểm định trên holdout mới; không dự báo Private.

## ZIP, source và dữ liệu đã được kiểm

Input `outputs_kaggle/results_h20.zip`:48.225.346byte,22members,113.728.896byte giải nén. SHA256:

`73b29b05f4209f0fd1536ffe15285c99f3e49b0926ab46c0399fbdb8b38e742b`.

- CRC22members, hash mọi member, payload_manifest/certificates/source PASS. Source rank/cache-reader trongZIP trùngbyte với NB20CPU hiện hành; không thực thi code từ input. Source scan không có import LLM hoặc lệnh estimator.fit/fit_predict/fit_transform.
- 699.960OOF/11.689fraud/coverage100%,299.984test; ID/nhãn/fold/riskgroup/order đối chiếu dữ liệu chính thức và NB19 PASS. Riskgroup không dùng nhãn để tạo.
- Fit/held certificates đúng ID và không giao nhau. Scope manifests trong20 trùngbyte manifests19. Control logits khớp NB19control160; XGB logits khớp nhánh đầu common_branches của cả ba outer folds và full-refit. Không dùng candidate320 làm parent, không lấy dự đoán full-refit để giả lập OOF.
- Rank/CDF được tính lại độc lập bằng NumPy midrank cho từng outer-held batch riêng, test riêng; sai số logit tối đa2,39e−13. Không rank chung OOF của nhiều folds. AUC tính lại bằng rank-sum; metric sai khác tối đa1,11e−16 so với notebook.
- Bốn submission đều299984ID duy nhất, đúng hai cột id,is_fraud, đúng sample/order và hữu hạn trong[0,1]. Không thấy lỗi kỹ thuật giải thích mức giảm AUC.

| File | Vai trò | SHA256 |
|---|---|---|
| submission.csv | Experimental gốc0,95237 | ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe |
| submission_original_experimental_095237.csv | Trùngbyte submission.csv | ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe |
| submission_control_reproduced.csv | Control160 dùng lại | c8f66e4f5ba662005b9d4e2eba7dc790b8e48530a48166077d7ea100872cd8e2 |
| submission_h20_global_rank20.csv | Candidate mới, không khuyến nghị nộp | bd659187c893ac2866187d99a109688c35ed1e46b171241f9bc1bc03f91952c1 |

SHA controlCSV20 khác controlCSV19 vì format số khi ghi; chênh xác suất tối đa chỉ2,22e−16. Control OOF giống hệt về metric, không có lần train mới hoặc refit drift ở NB20. File gốc giữ nguyên byte qua19→20.

Test candidate/control Spearman0,999960762; mean absolute probability difference0,000159894,max0,0227071,top3000thay17ID. Đây chỉ là độ khác biệt đầu ra, không có nhãn test để chấm AUC. Không có log thời gian FULL trong ZIP, nên không tự gán runtime cụ thể cho20; source xác nhận cache-only không train.

## Mức giảm nằm ở đâu

Nhóm predictor cố định từ thiết kế H21 trước khi nhận kết quả: `2*(cvv_retry_count>0)+any(six risk flags)`.

| Nhóm | Dòng | Fraud | Control AUC nội nhóm | Delta AUC nội nhóm, ppm |
|---|---:|---:|---:|---:|
|0:CVV=0,không riskflag|505945|1998|0,898617435|−39,821286|
|1:CVV=0,có riskflag|136143|3992|0,912798560|+0,545923|
|2:CVV>0,không riskflag|43210|1872|0,900023307|−47,535214|
|3:CVV>0,có riskflag|14662|3827|0,918769740|+24,200815|

Các delta nội nhóm không cộng thành delta pooled. Đã tính đủ16 loại cặp positive-group/negative-group với đúng trọng số số cặp:

- Các cặp cùng nhóm đóng góp **−5,280478ppm**.
- Các cặp khác nhóm đóng góp **−9,223077ppm**, tương ứng **63,59% mức giảm ròng**.
- Tổng đúng−14,503555ppm. Mỗi outer fold cũng có đóng góp cặp khác nhóm âm, lần lượt−12,133100/−2,041202/−13,301099ppm.

Đây là phân rã mô tả của kết quả, không chứng minh một cơ chế nhân quả. NB20 giữ thang xác suất của toàn batch nhưng có thể thay phân phối điểm của từng nhóm; rank80/20 trong nhóm là giả thuyết hợp lý để kiểm tra tiếp, chưa có bằng chứng nó sẽ khắc phục mức giảm. Trong nhóm0/2 cũng có suy giảm, nên sửa phạm vi rank có thể vẫn không thắng.

## Hướng đi tiếp theo, theo thứ tự

**Lượt ngay: dùng lại NB21 đã có, không tạo notebook hay sweep mới.** Đây là phép thử đã đăng ký trước kết quả20: giữalpha.20, chỉ đổi phạm vi rank/CDF sang bốn nhóm predictor. Map về thang control trong từng nhóm; min512hàngFULL,nhóm nhỏ giữ control. Không dùng nhãn để chọn nhóm/routing, không fit model hoặc LLM.

- Notebook: `notebooks/21_Experimental_Conditional_Rank20.ipynb`,SHA256 f4388b6335b1e32e27f27629c447631a282b1e3514477d5d39d3000e6534469e.
- Kaggle: **CPU/AcceleratorNone**,gắn competition+**OutputNB20 có results_h20.zip**;giữMODEAUTO,H20_ZIP_PATHNone. Nếu có nhiều ZIP20,điền H20_ZIP_PATH tại cell cấu hình.
- ZIP20 này đủ payload/test/certificates cho21; đã đối chiếu source/schema và hash. Chưa chạy FULL21 local hoặc trênKaggle trong audit này. NB21 đã smoke trước đóexit0,CPU2048train/512test,proxyOOF,không chứng minh AUC thật.
- Tải về `results_h21.zip`. Candidate là `submission_h21_conditional_rank20.csv`. `submission.csv` vẫn bản Experimental gốc. Mang ZIP về kiểm trước khi submit.
- Đánh giá đúng hai đối chứng: H21vsH20 theo gate đã đăng ký và H21vscontrol160 theo điều kiện không giảm pooledAUC. **Chỉ phục hồi từ NB20 yếu hơn chưa đủ chứng minh đã cải thiện nền.** Nếu H21 chỉ vừa ngang control hoặc delta không thuyết phục, tiếp tục giữ bản gốc.

**Nếu21khôngvượtcontrol: dừng nhánh rank20 trong cấu hình đã thử.** Chuyển ưu tiên sang tìm thông tin bổ sung từ lỗi OOF của control, đặc biệt nhóm0 có505945dòng/1998fraud,không có riskflag hoặc CVVretry. Đối chiếu source hiện tại và lịch sử trước khi chọn đúng một block feature/tương tác mới; fit mọi thống kê dùng nhãn trong fold. Nhóm0 là vùng cần khảo sát, không phải lý do tự động train riêng hay đặt trọng số hậu nghiệm theo các delta vừa xem. Không lặp CQ12/neighborhood/inner-fold chỉ vì muốn thêm mô hình.

Về runtime, lượt feature mới nếu có nên dùng lại L1 cache đúng scope và chỉ fit nhánh thay đổi. Cần có OOF đúng của nhánh mới và control cùng ID/fold/seed. Không train lại nền6giờ, không dùng score test làm OOF, không tự gán điểm0,95239 trong ảnh cho công thức hiện tại. Muốn tái lập bản0,95239 cần source/các CSV đúng bản, tên file chưa đủ xác nhận thuật toán.

MốcA/B lịch sử vẫn giữ riêng. OOFOuter3 của20 không phải OOF của blendB hoặc baseline10-fold; không so số AUC khác protocol để xếp winner.

## Artifact và lệnh kiểm tra

```powershell
& 'C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 'outputs/20_21_rank_research/analyze_full_h20.py'
```

Đã chạy process mới,exit0≈29,79giây. Đây là phân tích artifact FULL đã trả về, **không phải huấn luyện local hoặc chạy notebookFULL**. Không sửa notebook19/20/21 hoặc ZIP gốc, không dùng KaggleAPI/CLI/browser/push/submit.

Kết quả trong `outputs/20_21_rank_research/full_results_20261130/`:analysis_summary.json,archive_member_hashes.csv,certificate_and_rank_checks.csv,recomputed_metrics_by_fold.csv,submission_integrity.csv,risk_group_diagnostics.csv,positive_negative_group_pair_decomposition.csv,test_prediction_comparisons.csv.
