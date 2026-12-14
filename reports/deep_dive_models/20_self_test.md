# 20. Tự kiểm tra, bài tính và phiếu ôn nhanh

**[Kiến thức nền]** Tự trả lời phần câu hỏi trước khi mở đáp án cuối file. Các bài tính dùng đúng dữ liệu đã chạy trong labs; ký hiệu “tự đặt” tách khỏi số lịch sử. Phiếu ôn được soạn ngắn để in từng phiếu khoảng một trang; Markdown không cố định số trang in.

Mục lục: [40 câu](#questions) · [10 bài tính](#exercises) · [10 câu thay đổi](#whatif) · [Phiếu ôn](#sheets) · [Đáp án và nguồn](#answers). [Lộ trình](00_START_READING.md), [pipeline](10_pipeline_end_to_end.md).

<a id="questions"></a>
## 40 câu từ nhớ đến phân tích

### Nhớ

- **Q01 [Từ repo]** V1 có những họ mô hình nền nào?
- **Q02 [Từ repo]** V3 research và release V2 có phải hai kiến trúc riêng nối tiếp nhau không?
- **Q03 [Kiến thức nền]** OOF là gì?
- **Q04 [Từ repo]** Kể đủ 10 short IDs thành viên final V3.
- **Q05 [Từ repo]** Hai cột nào lưu probability trong bank V3?
- **Q06 [Kiến thức nền]** Simplex ràng buộc weights như thế nào?
- **Q07 [Từ repo]** Platt final nhận bao nhiêu cột?
- **Q08 [Từ repo]** D3 trong exp_d_cat_ebm.py thực sự gọi class nào?
- **Q09 [Từ repo]** V5.1 dùng output V4 hoặc Grandmaster làm base input bắt buộc không?
- **Q10 [Từ repo]** CSV V1 có tự mang nghĩa probability fraud không?

### Hiểu

- **Q11 [Kiến thức nền]** Vì sao cần sigmoid sau margin?
- **Q12 [Kiến thức nền]** Spline giúp logistic phi tuyến theo raw x như thế nào?
- **Q13 [Kiến thức nền]** Vì sao nhóm TE chưa thấy trả prior?
- **Q14 [Kiến thức nền]** Vì sao metric AUC không đồng nghĩa objective AUC?
- **Q15 [Từ repo]** Vì sao B5 và B6 phụ thuộc nhau?
- **Q16 [Từ repo]** Vì sao không chỉ nhìn weight A3 rồi quyết định bỏ GLM?
- **Q17 [Kiến thức nền]** Vì sao average probability khác sigmoid average margin?
- **Q18 [Kiến thức nền]** Vì sao calibration slope dương giữ ranking?
- **Q19 [Kiến thức nền]** Tại sao mean weights chưa đủ tái tạo test V3?
- **Q20 [Từ repo]** Sự khác nhau giữa a, b của simplex optimizer và Platt là gì?

### Áp dụng

- **Q21 [Kiến thức nền]** Muốn blend hai CSV cùng số dòng nhưng xáo thứ tự, phải làm gì trước?
- **Q22 [Từ repo]** C2 predict output_margin với DMatrix đã có base_margin: có cộng GLM thêm không?
- **Q23 [Từ repo]** B6 raw_score residual: phải làm gì với m_apply?
- **Q24 [Kiến thức nền]** Nếu tăng α TE, nhóm ít quan sát thay đổi thế nào?
- **Q25 [Từ repo]** Nếu tăng min_child_weight XGBoost từ 10 lên 20, có phải đổi minimum leaf rows từ 10 lên 20 không?
- **Q26 [Kiến thức nền]** 699960 dòng, 5 fold đều: outer train/validation có bao nhiêu dòng?
- **Q27 [Kiến thức nền]** Với max_depth 2 và num_leaves 3, cây có bắt buộc4 lá không?
- **Q28 [Từ repo]** Một nhóm raw categorical có ít category: có chắc CatBoost luôn dùng ordered target statistics không?
- **Q29 [Từ repo]** Nếu dùng β normalized để báo cáo trong lr_stdlogit thay classifier.decision_function, có bảo đảm tái lập predictor không?
- **Q30 [Kiến thức nền]** OOF row fold1 được tạo bởi base fit gồm fold0; dùng nó làm meta-train để chấm fold0 có phụ thuộc nhãn chéo nào?

### Phân tích

- **Q31 [Kiến thức nền]** Tất cả 5 folds thắng có đủ chứng minh cải thiện private không?
- **Q32 [Từ repo]** Có thể lấy OOF 0.95107708 ghi làm OOF V5.1 full refit không?
- **Q33 [Kiến thức nền]** Bootstrap một winner đã chọn sau nhiều trial bỏ sót uncertainty nào?
- **Q34 [Từ repo]** B4 thua B2 có chứng minh chỉ depth 3 gây giảm không?
- **Q35 [Kiến thức nền]** Đề xuất protocol kiểm toàn kiến trúc nghiêm ngặt hơn.
- **Q36 [Từ repo]** Vì sao không khẳng định đã tái tạo mọi trung gian của ID 699960 từ raw?
- **Q37 [Kiến thức nền]** Một model có AUC riêng thấp hơn có thể giúp blend không?
- **Q38 [Từ repo]** Tên “Natural cubic spline” có đủ xác định thuật toán và scope V1 không?
- **Q39 [Kiến thức nền]** Vì sao không fit meta từ predictions in-sample của full models rồi gọi đó là OOF?
- **Q40 [Từ repo]** Hãy phân biệt A, B, V1, V3 và V5.1 bằng một câu mỗi tên.

<a id="exercises"></a>
## 10 bài tính bằng tay

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** E01–E09 dùng tám dòng toy của các bài 01–09; E10 dùng pilot thật có nguồn. Các đáp án đã được code kiểm, không tính nhẩm.

- **E01** Dòng4 bài 01 có z=.2. Tính sigmoid(z).
- **E02** Dùng bảng8 dòng bài 01, tính mean BCE trước/sau một update; đối chiếu softplus(z)−yz.
- **E03** Với x, y bảng bài 01 và w=b=0, tính gradient_w, gradient_b rồi update với step.4.
- **E04** TE dòng 0 có s0, n1, π.5, α2. Tính p, logit(p), và probability của nhóm chưa thấy.
- **E05** Newton leaf có G=1, H=.5, λ=1. Tính v=−G/(H+λ).
- **E06** Lấy hàng0 bảng offset bài 03: cộng margin−1.8 và correction đã in trong bảng, rồi sigmoid; không cộng margin hai lần.
- **E07** Dòng0 bài 07 có ranks.125, .25, .375. Tính45/35/20 rank, mean(.1, .15, .25), sigmoid(mean logit của ba p).
- **E08** Lấy logit(p1=.1), μ vàσ trong bài 08. Tính standardized value dòng 0/cột 1.
- **E09** Dùng S dòng 0 bài 08 và weights tự đặt[.2, .3, .5], tính tổng score. Không dùng weights learned để trả lời bài này.
- **E10** Dùng5 pilot thật C0[2750, 2173, 2312, 2159, 2515], tính median rồi round(1.10 ×median).

<a id="whatif"></a>
## 10 câu “thay X bằng Y”

- **W01 [Kiến thức nền]** Thay logit blend bằng probability blend thì sao?
- **W02 [Kiến thức nền]** Thay cross-fit TE bằng bảng học toàn train rồi apply chính train thì sao?
- **W03 [Kiến thức nền]** Thay GLM OOF margin bằng margin in-sample cho train residual trees thì sao?
- **W04 [Kiến thức nền]** Bỏ normalization trước simplex thì sao?
- **W05 [Kiến thức nền]** Cho phép weight âm thay simplex không âm thì sao?
- **W06 [Kiến thức nền]** Thay cây3 lá bằng 16 lá thì sao?
- **W07 [Kiến thức nền]** Thêm Platt có slope dương để nâng AUC thì sao?
- **W08 [Kiến thức nền]** Thay meta bank OOF V3 bằng output test full-refit để học weights thì sao?
- **W09 [Kiến thức nền]** Thay median 5 pilot bằng maxpilot thì sao?
- **W10 [Kiến thức nền]** Giữ cùng pipeline nhưng đổi CV seed thì sao?

<a id="sheets"></a>
## Phiếu ôn theo mô hình/cơ chế

<a id="sheet1"></a>
### Phiếu 1: GLM

**[Kiến thức nền]** Logistic cộng các cột design matrix trên margin rồi sigmoid. BCE và AUC trả lời hai câu hỏi khác nhau. Spline giúp mô hình tuyến tính theo hệ số nhưng cong theo raw x; encoder có nhãn cũng phải được fit đúng scope. Tăng max_iter chủ yếu cho solver hội tụ, không trực tiếp thêm capacity như thêm cây.

**[Từ repo]** V1 dùng C=1, max_iter=500. A3 gọi recipe A1, C=1; A4 C=.5; cả hai có năm seed, lbfgs, max_iter=600, tol=1e-4. A3 còn tạo offset cho B5/B6/C2/D2; A2 với OHE 2D không giữ trong final.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](01_logistic_glm.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet2"></a>
### Phiếu 2: LightGBM

**[Kiến thức nền]** Boosting cộng cây nhỏ; gradient/Hessian giúp xác định correction theo nhóm. Leaf-wise ưu tiên lá có gain tốt, vẫn chịu giới hạn độ sâu/số lá. Metric AUC không đổi objective binary. Khi so recipe đổi nhiều tham số, không quy gain/loss riêng cho một tham số.

**[Từ repo]** Cây V3 nhận 69 cột. B2 ba lá/2800 vòng; B3 bốn lá/2200 vòng. B5/B6 offset bốn lá, lr=.025; V5.1 dùng 376 vòng. B5 ba seed là subset B6. B2/B3 trả probability; B6 raw residual phải cộng m_apply.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](02_lightgbm.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet3"></a>
### Phiếu 3: XGBoost

**[Kiến thức nền]** Hessian đo độ cong; min_child_weight không trực tiếp là số dòng. Base margin phải cùng thang logit và đúng ID. Đổi thang baseline dù giữ AUC vẫn có thể đổi gradients và cây. Trong residual learning, trừ baseline khỏi output không tương đương train lại model không baseline.

**[Từ repo]** C0 dùng lossguide, ba lá; C2 năm lá, max_depth=0; C1 bị loại. DMatrix apply có base_margin nên output_margin đã gồm nền. Source giới hạn tới best_iteration+1 khi cần. V5.1 C0=2543, C2=844 vòng; TASK refit không dùng rank: pairwise.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](03_xgboost.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet4"></a>
### Phiếu 4: CatBoost

**[Kiến thức nền]** Cây đối xứng dùng chung điều kiện mỗi tầng nhưng leaf values khác nhau. Categorical processing và Ordered boosting là các lựa chọn cần phân biệt. Một thành viên AUC thấp có thể bổ sung, nhưng correlation thấp chưa đủ chứng minh gain. Variation pilot không chứng minh nguyên nhân private gap.

**[Từ repo]** D1/D2 nhận 69 features, categorical chuyển string. D1 depth=3, lr=.03, L2=10, random_strength=1.5, ba seed; D2 depth=3, lr=.025, L2=15, năm seed. Full rounds3611/1178. Pool RawFormulaVal đã gồm baseline. one_hot_max_size=16; source không ép boosting_type.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](04_catboost.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet5"></a>
### Phiếu 5: HistGBDT D3

**[Kiến thức nền]** Histogram gom giá trị vào bin để cộng thống kê và tìm ranh giới nhanh hơn. Nó không đồng nghĩa EBM hoặc một implementation LightGBM. Có thể mất chi tiết ở bên trong bin. Loại một model khỏi một pool không có nghĩa thuật toán đó vô dụng trên mọi dữ liệu.

**[Từ repo]** D3 dùng HistGradientBoostingClassifier, max_iter=1500, lr=.03, bốn lá, depth=2, min_samples_leaf=80, L2=5, validation_fraction=.1, patience=50, ba seed; output margin. Có research checkpoint nhưng không trong final10 hoặc V5.1. Toy không chạy sklearn thật.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](05_histgbdt_research.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet6"></a>
### Phiếu 6: TE và spline

**[Kiến thức nền]** TE dùng tỷ lệ nhóm có smoothing, rồi có thể logit. Unseen trả prior; tăng alpha kéo về prior mạnh hơn. Prior và counts đều phải loại inner held khi encode train. Spline tạo các basis; số category/knots và scope fit ảnh hưởng design matrix. Smoothing không xóa leakage.

**[Từ repo]** GLM exact continuous dùng α=50, cột khác30; digit50. Tree int/dec100, exact20, lead2 dùng α=50. V3 degree=3, uniform10 knots cho risk/velocity, quantile7 knots nhóm khác. V1 spline fit train+test trước CV; V3 fit trong GLM scope. Source không khai báo natural boundary riêng.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](06_target_encoding_splines.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet7"></a>
### Phiếu 7: Blend và averaging

**[Kiến thức nền]** Căn ID và thang trước khi cộng. Probability/logit/rank blend khác nhau; sigmoid không đổi chỗ với mean. Rank score không tự là probability. Averaging seed không tạo sample độc lập; averaging fold khác full refit. Bất biến AUC một vector không bảo đảm các weighted sums tương đương.

**[Từ repo]** V1 average base rồi rank, weights GLM=.45/XGB=.35/LGB=.20; fallback GLM/LGB=.5/.5. B2/B3 average probability rồi meta logit, các nhánh khác average margin. B benchmark là logit blend GM80/V5.1_20, còn A là GM pin gốc.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](07_rank_seed_fold_blends.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet8"></a>
### Phiếu 8: Simplex meta

**[Kiến thức nền]** Simplex là weights không âm, tổng một; chuẩn hóa căn đơn vị score. Không diễn giải mean weight như phần trăm đóng góp AUC. Cần các bộ mean/std/w từng fold để tái tạo predictor. Base OOF không tự chứng minh meta/selection đã outer-nested độc lập toàn pipeline.

**[Từ repo]** Ma trận thật là699960 ×10 OOF và299984 ×10 test. SLSQP maxiter=200, ftol=1e-8, BCE+L2 weights1e-4; a∈[.1, 10], b∈[−10, 0]. Hàm trả w, blend lấy S@w, test mean qua5 folds. V5.1 giữ OOF V3 và thay test full refit. Mean weights chỉ là metadata V3.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](08_simplex_meta.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet9"></a>
### Phiếu 9: Platt

**[Kiến thức nền]** Platt là logistic một cột score. Positive slope giữ ranking toán học, trừ ties/số học; mục tiêu là thang xác suất. Chấm lại dữ liệu fit mapping không là heldout calibration. Thang score CV chuyển sang full refit là giả định cần đánh giá, không tự bảo đảm đúng.

**[Từ repo]** Source calibration dùng C=10, max_iter=1000, fit rồi assert slope>0. V3 coefficient2.2387013215821976, intercept−6.475622240279092. Thiếu hệ số calibration riêng V5.1 đã lưu; không coi V3 coefficient là xác minh riêng run V5.1.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](09_platt_calibration.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet10"></a>
### Phiếu 10: Logistic stacking

**[Kiến thức nền]** Logistic meta nhận nhiều OOF score, khác GLM nhận feature và Platt nhận một score. Hệ số không buộc dương/tổng một; coefficient âm có thể bù cột tương quan. Hệ số normalized để báo cáo không thay được predictor có intercept/scale thật. Nhiều lần thử C cần validation phù hợp.

**[Từ repo]** Research grid C=.01/.05/.20 ở full pool, .05/.20 sau pruning; max_iter=1000. Prediction dùng classifier.decision_function; normalized β để báo cáo. Final V3/V5.1 chọn simplex, không thêm lr_stdlogit sau nó.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](11_logistic_meta_research.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="sheet11"></a>
### Phiếu 11: Selectors và rounds

**[Kiến thức nền]** Selector dùng nhãn để chọn predictor nên cũng thuộc quá trình học. Greedy không bảo đảm global optimum. LOO model khác bỏ một row. Paired bootstrap giữ cặp prediction cùng dòng nhưng không bao phủ mọi uncertainty do refit/selection. Median×hệ số chốt trước là heuristic, không là định luật.

**[Từ repo]** Hill climbing100 steps, tol=1e-7; prune delta≥−3e-6. V1 bootstrap500, gate lower>0, tail fraction<.05; V3 bootstrap1000. V5.1 dùng round(1.10 ×median năm pilot); C0 median 2312→2543 vòng. Hygiene test không nhãn không là test AUC.

**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng](12_selectors_and_rounds.md); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.

---

<a id="answers"></a>
## Đáp án và nguồn — chỉ mở sau khi tự làm

### Đáp án Q01–Q40

**Q01 [Từ repo]** GLM/logistic, LightGBM và XGBoost ba seed. Nguồn: V1 cells13, 15, 17; [bài 01–03](01_logistic_glm.md).

**Q02 [Từ repo]** Không; đó là hai tên cho cùng bản phát hành được xác minh bằng byte notebook/CSV. Nguồn: Canonical_Flow §1/5; [kiểm kê](00_model_inventory.md).

**Q03 [Kiến thức nền]** Prediction cho một dòng train từ phần fit không chứa dòng đó; còn phải xét scope encoder và toàn pipeline. Nguồn: [pipeline](10_pipeline_end_to_end.md#oof).

**Q04 [Từ repo]** A3, A4, B2, B3, B5, B6, C0, C2, D1, D2. Nguồn: V3 cell 18 dòng 5–16; V51 cell 4 SHORT.

**Q05 [Từ repo]** B2 và B3; meta đổi logit sau khi average probability. Nguồn: V51 cell 6 matrix; [bài 07](07_rank_seed_fold_blends.md).

**Q06 [Kiến thức nền]** Không âm và tổng bằng 1. Nguồn: V3 cell 18 dòng 39–43; [bài 08](08_simplex_meta.md).

**Q07 [Từ repo]** Một score ensemble, không trực tiếp10 cột base hoặc24 raw features. Nguồn: V3 cell 20 dòng 6–7; [bài 09](09_platt_calibration.md).

**Q08 [Từ repo]** HistGradientBoostingClassifier của sklearn. Nguồn: Script dòng 262–277; [bài 05](05_histgbdt_research.md).

**Q09 [Từ repo]** Không; predictor refit đọc raw competition data và bank V3. Nguồn: Canonical_Flow §2/7; V51 load_base/full_refit.

**Q10 [Từ repo]** Không; code final là rank blend, dù các giá trị trong0–1. Nguồn: V1 cell 25; [bài 07](07_rank_seed_fold_blends.md).

**Q11 [Kiến thức nền]** Margin có thể nằm ngoài0–1; sigmoid đổi sang khoảng xác suất, nhưng calibration thực tế còn phải được kiểm. Nguồn: [bài 01 mục4–5](01_logistic_glm.md#s4).

**Q12 [Kiến thức nền]** Tạo nhiều basis theo x rồi học tổng có hệ số; tuyến tính theo β nhưng cong theo raw x. Nguồn: [bài 06](06_target_encoding_splines.md).

**Q13 [Kiến thức nền]** Với n=s=0, công thức còn απ/α=π. Nguồn: [bài 06 mục5](06_target_encoding_splines.md#s5).

**Q14 [Kiến thức nền]** Metric chấm/xác định stopping; gradient để fit phụ thuộc objective như binary loss. Nguồn: V3 cell 12 dòng 117; [bài 02](02_lightgbm.md).

**Q15 [Từ repo]** B5 average ba prediction seed thuộc cùng năm fit của B6 trong notebook final. Nguồn: V3 cell 12 dòng 131–137; V51 cell 13 dòng 21.

**Q16 [Từ repo]** A3 còn cung cấp offset; bỏ riêng cột A3 chưa bỏ ảnh hưởng GLM trong B5/B6/C2/D2. Nguồn: V3 cells10, 12, 14, 16; [bài 01](01_logistic_glm.md).

**Q17 [Kiến thức nền]** Sigmoid là phi tuyến, nên không đổi chỗ với mean nói chung. Nguồn: [bài 07 mục5–6](07_rank_seed_fold_blends.md#s5).

**Q18 [Kiến thức nền]** Affine với slope dương và sigmoid tăng đều giữ thứ tự toán học; cần xét ties do máy/clipping. Nguồn: [bài 09](09_platt_calibration.md).

**Q19 [Kiến thức nền]** Cần μ, σ, w của từng meta fold và mapping calibration, không chỉ mean w. Nguồn: [bài 08 mục5/8](08_simplex_meta.md#s5).

**Q20 [Từ repo]** a, b simplex giúp tìm w rồi bị bỏ; Platt fit một mapping khác từ score OOF. Nguồn: V3 cell 18 dòng 28–43, cell 20; [bài 08–09](08_simplex_meta.md).

**Q21 [Kiến thức nền]** Kiểm schema, ID không thiếu/trùng, tập ID khớp; reindex theo sample rồi kiểm thang/finite. Nguồn: baseline00 cell 3; [bài 07](07_rank_seed_fold_blends.md).

**Q22 [Từ repo]** Không; prediction đã gồm baseline. Nguồn: V3 cell 14 dòng 75–90; [bài 03](03_xgboost.md).

**Q23 [Từ repo]** Cộng đúng một lần vào raw residual của LightGBM. Nguồn: V3 cell 12 dòng 124–125; [bài 02](02_lightgbm.md).

**Q24 [Kiến thức nền]** Bị kéo mạnh hơn về prior; không có bảo đảm AUC tăng. Nguồn: [bài 06 mục5/8](06_target_encoding_splines.md#s5).

**Q25 [Từ repo]** Không; tham số ràng buộc tổng Hessian. Mức ảnh hưởng phụ thuộc p của các dòng. Nguồn: [bài 03 mục8](03_xgboost.md#s8).

**Q26 [Kiến thức nền]** 559968 train và139992 validation; phép tính đã chạy trong builder. Nguồn: [pipeline shape](10_pipeline_end_to_end.md#shape).

**Q27 [Kiến thức nền]** Không; tối đa theo cả hai ràng buộc và split hợp lệ, có thể ít hơn 3. Nguồn: [bài 02 mục4/12](02_lightgbm.md#s4).

**Q28 [Từ repo]** Không; one_hot_max_size16 có thể khiến category xử lý one-hot; source không ép boosting_type. Nguồn: [bài 04 mục4/8](04_catboost.md#s4).

**Q29 [Từ repo]** Không; prediction dùng coefficients/intercept thật, normalization báo cáo là bước khác. Nguồn: exp_e_ensemble.py dòng 175–184; [bài 11](11_logistic_meta_research.md).

**Q30 [Kiến thức nền]** Meta-train feature có thể phụ thuộc y fold0 qua base fit; đây là lý do chưa outer-nested toàn pipeline. Nguồn: [pipeline OOF](10_pipeline_end_to_end.md#oof).

**Q31 [Kiến thức nền]** Không; folds có tương quan, selection có thể đã xem chúng, private labels/phân phối chưa biết. Nguồn: [bài 12 mục9–10](12_selectors_and_rounds.md#s9).

**Q32 [Từ repo]** Không; đó là baseline V3, V5.1 giữ OOF cũ và thay test vectors. Nguồn: V51 cell 13 dòng 23; [pipeline](10_pipeline_end_to_end.md#v51).

**Q33 [Kiến thức nền]** Việc refit, thử hyperparameter/member/rule và chọn winner trên cùng validation. Nguồn: [bài 12](12_selectors_and_rounds.md).

**Q34 [Từ repo]** Không; B4 còn đổi lr, leaves, min_child, L1/L2, colsample, rounds và seed count. Nguồn: exp_b_lgb.py dòng 212–228; [bài 02](02_lightgbm.md).

**Q35 [Kiến thức nền]** Giữ outer validation ngoài cùng; dựng lại encoder/base OOF/margin/selector/meta/calibration chỉ bên trong outer train rồi apply validation một lần. Nguồn: [pipeline OOF](10_pipeline_end_to_end.md#oof).

**Q36 [Từ repo]** Thiếu serialized transforms/β hoặc per-fold meta normalization/weights/calibration riêng; chỉ có một số prediction đã lưu và final CSV. Nguồn: [trace thật](10_pipeline_end_to_end.md#trace).

**Q37 [Kiến thức nền]** Có thể nếu sửa bất đồng hữu ích; cần OOF/ablation phù hợp, correlation thấp chưa đủ. Nguồn: [bài 04](04_catboost.md).

**Q38 [Từ repo]** Không; code gọi SplineTransformer degree3 và fit train+test trước CV; không tự kết luận natural boundaries từ comment. Nguồn: V1 cell 7 dòng 74–80; [bài 06](06_target_encoding_splines.md).

**Q39 [Kiến thức nền]** Các score đã học nhãn chính dòng; đó là distribution khác prediction ngoài mẫu và không đáp ứng định nghĩa OOF. Nguồn: [bài 08](08_simplex_meta.md).

**Q40 [Từ repo]** A=GM pin gốc; B=logit80/20 A/V5.1; V1=tri-model rank tiền thân; V3=10 cột simplex/Platt, releaseV2; V5.1=full refit V3 dùng OOF V3 cho meta. Nguồn: AGENTS.md; Canonical_Flow; [pipeline](10_pipeline_end_to_end.md).

### Lời giải E01–E10

**E01 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** 1/(1+exp(−.2))=0.549833997312. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E02 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ban đầu mỗi dòng có softplus(0)=log(2); mean=0.693147180560. Sau cập nhật lấy từng z, y ở bài 01 rồi cộng softplus(z)−yz, chia8=0.620191498880. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E03 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Σ[(.5−y)x]/8=-0.5; Σ(.5−y)/8=0.0; w=0−.4 ×(−.5)=0.2. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E04 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** p=(0+2 ×.5)/(1+2)=0.333333333333; logit=-0.693147180560; unseen=(0+2 ×.5)/(0+2)=0.5. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E05 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** v=−1/(.5+1)=-0.666666666667; dấuâm làm giảm margin nhóm có g dương. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E06 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Correction=0.004501063288; z=−1.8+correction=-1.795498936712; sigmoid=0.142399860124. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E07 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Rankscore=.45 ×.125+.35 ×.25+.20 ×.375=0.21875; meanp=0.166666666667; sigmoidmeanlogit=0.157517989264. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E08 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** logit(.1)=-2.197224577336; μ=-0.433781614241; σ=1.234412836386; (z−μ)/σ=-1.428568231888. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E09 [Kiến thức nền] [Ví dụ minh họa, số tự đặt]** .2 ×S1+.3 ×S2+.5 ×S3=-0.914084429555. Các S=[-1.428568, -0.770384, -0.794511]; phép tính dùng giá trị chưa làm tròn trong JSON. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

**E10 [Từ repo]** Sắp xếp2159, 2173, 2312, 2515, 2750; median 2312; ×1.10=2543.2; round2543. Nguồn thật: V5.1 rounds_5 fold.csv/rounds_full.json. Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).

### Gợi ý trả lời W01–W10

**W01 [Kiến thức nền]** Các khoảng cách score được phối khác; ngay ví dụ bài 07 hai output khác nhau. Phải kiểm định một thay đổi, không suy từ invariance AUC từng cột. Xem [bài liên quan](07_rank_seed_fold_blends.md).

**W02 [Kiến thức nền]** Nhãn chính dòng có thể lọt vào feature, nhất là nhóm hiếm; smoothing không xóa leakage. Xem [bài liên quan](06_target_encoding_splines.md).

**W03 [Kiến thức nền]** Cây học trên nền tự tin do đã thấy nhãn của dòng; không tương ứng apply ngoài mẫu. Xem [bài liên quan](03_xgboost.md).

**W04 [Kiến thức nền]** Weight có thể bù khác biệt đơn vị/variance thay vì chỉ khai thác tín hiệu; đây là recipe mới. Xem [bài liên quan](08_simplex_meta.md).

**W05 [Kiến thức nền]** Mở rộng họ meta và có thể bù các cột tương quan; đồng thời tăng tự do/phương sai, cần regularization/validation. Xem [bài liên quan](11_logistic_meta_research.md).

**W06 [Kiến thức nền]** Cho nhiều phân vùng hơn; có thể bắt thêm tương tác hoặc noise. Chỉ outcome validation phù hợp mới quyết định. Xem [bài liên quan](02_lightgbm.md).

**W07 [Kiến thức nền]** Nó không đổi thứ tự toán học của một score, trừ hiệu ứng ties/số học; mục tiêu là calibration. Xem [bài liên quan](09_platt_calibration.md).

**W08 [Kiến thức nền]** Test không có nhãn và không thay thế OOF train; dùng nó để tự tạo metric/OOF là sai scope. Xem [bài liên quan](10_pipeline_end_to_end.md).

**W09 [Kiến thức nền]** Thường chọn số vòng ít nhất không thấp hơn median, nhạy pilot cực đại; chưa có bằng chứng sẽ cải thiện. Xem [bài liên quan](12_selectors_and_rounds.md).

**W10 [Kiến thức nền]** Partition và distribution score thay đổi; so sánh cần cùng ID/fold/seed hoặc một protocol mới rõ ràng, không ghép metric lệch split. Xem [bài liên quan](10_pipeline_end_to_end.md).
