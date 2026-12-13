# Bàn giao Kaggle S6E11 sau NB26 — 30/11/2026

## Trạng thái cần giữ

Workspace: **D:\Antigravity_S6E11**. Bài toán phân loại gian lận, metric ROC-AUC. Dữ liệu gồm 699.960 dòng train, 11.689 trường hợp fraud, 299.984 dòng test và 24 cột đầu vào.

Người dùng báo lần mới nhất giảm Public còn **0,95237**, đã đặt output vào workspace và yêu cầu tổng hợp để chuyển chat. Lượt này đã phân tích ZIP NB26, chưa tạo, train hoặc smoke NB27.

**Giữ NB24 làm mốc vận hành:** `submission_h24_local_risk.csv` đạt Public **0,95239**, được người dùng xác nhận đúng tên file, và qua tiêu chí OOF đã đăng ký. NB25 cùng điểm Public nhưng chưa qua tiêu chí OOF. NB26 bị loại. Chưa có căn cứ kết luận mọi hướng xử lý dữ liệu đã kịch trần hoặc Private sẽ tăng.

**Không dùng LLM trong pipeline:** không GPT/API, pretrained language model, language embeddings hoặc nhãn do LLM tạo. RealMLP/PyTorch cho dữ liệu bảng trong nền hiện tại không phải LLM. Assistant viết mã không đồng nghĩa mô hình dự đoán dùng LLM.

## 1. Đúng danh tính CSV và các mốc

### NB24: bản đang giữ

- Trong `outputs_kaggle/results_h24.zip`: **submission_h24_local_risk.csv**.
- Bản sao nguyên byte: **outputs/24_local_risk/full_results_20261130/submission_nb24_public_095239.csv**.
- SHA-256: **aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709**.
- Public **0,95239**, đúng candidate này do người dùng xác nhận.
- OOF trong giao thức Outer3 hiện tại: **0.9508976806297231**.

### Experimental gốc của người bạn

- Trong `S6E11_Final_Results_95.237.zip`: **S6E11_ChatGPT_Experimental_AtomicV2_TripleSmooth.csv**.
- SHA-256: **ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe**.
- Public **0,95237**, do người dùng xác nhận. Primary trong ZIP là một đầu ra khác.
- `submission.csv` của NB19/20/21/23/24 chép nguyên byte Experimental gốc, không phải candidate mới.
- **Trong NB25/NB26, `submission.csv` giữ NB24 Public 0,95239.** Candidate mới xuất riêng. Original được giữ dưới tên `submission_original_experimental_095237.csv`.

### A/B lịch sử theo AGENTS.md

- A: `kaggle_inputs/gm_test.csv`, SHA-256 `de75abde42048336046c2400f320ff4deaab00f4194985479f919da2375e9a22`.
- V5.1 full refit: `kaggle_inputs/v51_refit_test.csv`, SHA-256 `10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816`.
- B = sigmoid(0.8 × logit(A) + 0.2 × logit(V5.1)). Không nhầm V5.1 full refit với fold-average.
- Giữ A/B, Champion cũ, Experimental, control train lại và NB24 riêng. **Chưa có OOF matched của blend B hoặc chính CSV Experimental gốc để chấm trực tiếp trong chuỗi Outer3 này.**

## 2. Giao thức và lịch sử kết quả

Các ZIP thật có trong **outputs_kaggle/**: `results_h19.zip`, h20, h21, h23, h24, h25 và h26. NB22 phục hồi cache trên CPU, không phải một thí nghiệm nâng điểm.

Chuỗi hiện tại dùng **Outer3, seed 2027**: mỗi held fold có 233.320 dòng, phần fit có 466.640 dòng. Full refit 699.960 → test 299.984 tách riêng. Các audit đã kiểm ID/nhãn/fold và fit/query không giao nhau.

Nhãn đã được dùng qua nhiều lượt phát triển. Đây không phải tập xác nhận độc lập mới; đổi split/seed không tự tạo holdout chưa từng dùng. CI được báo là CI conditional trên fitted scores, chưa bao gồm bất định refit, selection hoặc Private.

| Bản | Thay đổi và đối chứng | OOF AUC candidate | Delta AUC, ppm | Public | Quyết định |
|---|---|---:|---:|---|---|
| Control19 | Experimental-method penalty 160 train lại | 0.950874787600 | — | Chưa có | Đối chứng matched |
| NB19 | Penalty 160 → 320; so Control19 | 0.950877025580 | +2.237980 | 0.95236 | INCONCLUSIVE |
| NB20 | Global rank 80/20; so Control19 | 0.950860284044 | −14.503555 | Chưa có | REJECT |
| NB21 | Conditional risk rank 20; so NB20 | 0.950858090624 | −2.193420 | Chưa có | REJECT |
| NB23 | Risk-conditional atomic basis; so Control19 | 0.950875601501 | +0.813901 | 0.95236 | REJECT |
| **NB24** | Global LocalTargetRisk; so Control19 | **0.950897680630** | **+22.893030** | **0.95239** | **Qua gate; giữ mốc** |
| NB25 | Thêm context target-risk; so NB24 | 0.950906144310 | +8.463681 | 0.95239 | INCONCLUSIVE |
| NB26 | Đổi context query basis/reference; so NB25 | 0.950901505519 | −4.638791 | User báo 0.95237 | REJECT |

NB21 so Control19 là −16.696975ppm; delta trong bảng ghi theo đối chứng chính NB20. Một ppm AUC = 0,000001.

Gate H19/H23/H24/H25/H26 đã đăng ký: pooled delta ≥15ppm, macro ≥10ppm, ít nhất 2/3 fold dương, worst fold ≥−25ppm, delta logloss ≤2e−6 và delta AP ≥−1e−4. Đối chứng thay theo thí nghiệm. H20/H21 dùng gate 10/5 trước đây; không sửa lịch sử hoặc hạ gate sau khi thấy Public.

### NB24: bằng chứng tốt nhất đang có

Delta từng fold: **+14.357221 / +31.836940 / +20.298381ppm**. Logloss, AP và Brier đều cải thiện; tất cả tiêu chí qua gate. Fixed-score CI 95%: **[+5.904996, +39.881065]ppm**.

Public cao hơn Experimental gốc 20ppm theo điểm hiển thị. Control train lại chưa có Public, nên không quy toàn bộ chênh lệch Public cho riêng feature NB24.

### NB25: tăng nhỏ, chưa thay thế NB24

Delta từng fold so NB24: **+4.344198 / +22.815150 / −4.118285ppm**; macro +7.680354ppm. CI: [−6.468165, +23.395526]ppm. Logloss/AP/Brier hơi kém NB24. Chưa qua ngưỡng pooled 15ppm và macro 10ppm.

Candidate: `submission_h25_context_risk.csv`, SHA-256 **331191c06f781f34a7e56eb648965bfeeb2779edd9a0a302cc384f3f3bf4819b**. Người dùng xác nhận Public 0,95239. Hai CSV NB24/NB25 khác nhau: Spearman 0.999984640; top 3.000 thay 7 ID. Cùng điểm hiển thị không chứng minh cùng dự đoán hoặc hết tín hiệu.

### NB26: loại biến thể reference matching này

- AUC **0.9509015055192317**; so NB25 **−4.638790994ppm**; so NB24 +3.824889509ppm, chưa đủ bằng chứng chọn.
- Delta từng fold so NB25: **−4.043247741 / −5.767277838 / −2.000981071ppm**, cả ba đều âm. Gate **REJECT**.
- CI so NB25: [−9.881258809, +0.603676821]ppm. Không diễn giải thành khẳng định âm ở mọi lần refit.
- Khoảng cách L2 của mean basis so fit giảm từ khoảng 0.27–0.29 xuống 0.0067–0.0115, nhưng AUC giảm. Khớp thống kê feature không bảo đảm cải thiện thứ hạng ROC-AUC.
- CRC, source, ID, nhãn, fold, reference counts, 149 hệ số bất biến và bốn CSV đều PASS. Không optimizer/model training trong NB26. Tổng thời gian bốn scope được ghi là 72.067806 giây; không phải wall-clock toàn phiên.
- User báo Public lần này **0,95237** nhưng chưa gõ lại tên CSV trong tin cuối. Candidate được suy ra từ ngữ cảnh là `submission_h26_matched_reference.csv`, SHA-256 **204783271a8f139adea2e1e35e4d91bfc104afeb001a1bbf726e611b8befbe66**. Default NB26 vẫn là NB24, hash aa8… . Không trình bày tên CSV lần này như một xác nhận trực tiếp của user.

Audit thật: **outputs/26_matched_reference/full_results_20261130/analysis_summary.json**. ZIP26 SHA-256 **53b4dc5c72b81243ccd7611d2e0c44577a60949c32058fe965fdc989a8dc895c**, 26 members. Audit local 18,01 giây, chỉ đọc artifact và tính metric; không chạy FULL feature/model.

**Quyết định:** giữ NB24; dừng mở rộng context smoother và reference matching ở cấu hình hiện tại. Không kết luận toàn bộ feature engineering đã kịch trần.

## 3. Pipeline hiện tại và tín hiệu đáng giữ

L1 GM có GLM/trees/EBM/stack. Sáu nhánh L2 theo thứ tự:

`offset_xgb_v2, offset_cat, offset_lgb_v2, lgb4_v2, spline, realmlp`

Weights trong logit space: **[.24, .24, .14, .20, .02, .16]**. Smoother correction thêm weight **.24**. Smoother fit Bernoulli NLL với **L1 OOF margin làm offset**, không phải residual của toàn bộ ensemble.

Không dùng global OOF từ các outer folds khác để tự tạo residual training: mô hình tạo những OOF đó có thể đã học nhãn held fold hiện tại.

AtomicV2 dùng amount/hours/distance/balance trên lưới cent, so exact với neighbors và context merchant/count/foreign/card; fit-only, LOO cho fit rows, tổng tám cột. Original SmoothDesign có 108 cột; NB24 thêm 20 basis thành 128.

**LocalTargetRisk24** tạo bốn raw features:

- p0 = (sum_y + .5) / (n + 1).
- p_near = (sum_y_near + alpha × p0) / (n_near + alpha).
- p_exact = (sum_y_exact + beta × p_near) / (n_exact + beta).
- feature = clip(logit(p_exact) − logit(p_near), −3, +3).

Alpha = 200 và beta = 40, nhân n/466640. Radii của amount/hours/distance/balance lần lượt 25/10/10/100 cent. Cross-fit 5 inner folds FULL seed 2026; SMOKE dùng 2 folds seed 42. Permutation chia fold không dùng nhãn. Query dùng map toàn fit.

Source: **outputs/24_local_risk/local_target_risk.py**. Đã kiểm thay nhãn cả inner held fold không làm đổi raw feature của chính fold đó, cùng các kiểm tra batch/permutation/unknown/clip/single-class. Không thay target maps bằng cached L1 residuals: offset của reference rows có thể phụ thuộc gián tiếp nhãn inner held.

## 4. Cache và thời gian chạy

**outputs_kaggle/results_h19.zip** chứa bốn scopes, mỗi scope có:

- `l1_predictions.npz`: fit_id/query_id/y/z_fit/z_query.
- `common_branches.npz`: query_id/branches/names.
- Các smoother 160/320 và scope manifest.

Đọc manifests để tìm thư mục có key hash; tags outer0/1/2 và full_refit. ZIP19 SHA-256 **7a3ec9d88feacd5702c4ad33db3c420359c9f4998ca6b9adbd6b7aa22f7e9a54**. Runtime19 SHA-256 **fbb353d6ad9424877656cf0e2302528c55e12e631540ea41ffa12d5edae9a7eb**. Source hashes tại **outputs/22_cache_recovery/expected_cache_source.json**.

L1 frozen: 5 folds trong mỗi outer scope; 10 folds cho full refit; fold seed 2026; seeds 42/101/202; inner offset 3. L2 seeds 8337/2026/42.

NB19 ghi khoảng **6 giờ 47 phút** fit; L1 chiếm **91,6%**, riêng penalty 320 khoảng 27 giây. Scope totals của NB23/24/25/26 khoảng 96,20 / 81,21 / 128,99 / 72,07 giây nhờ dùng lại nền. **Không train lại L1 cho phép thử tiếp theo.** Chưa có benchmark H27; không hứa nó chạy trong cùng thời gian vì Ext36 có auxiliary LightGBM regressors.

Chưa có dữ liệu cấu hình và log máy local của người bạn để giải thích chắc chắn chênh lệch 20–30 phút với Kaggle. Các khả năng cần đối chiếu gồm cache/refit thực sự, số folds/seeds, CPU, số threads, GPU và package versions. Bật GPU không làm EBM/GLM hoặc mọi feature builder tự chuyển sang GPU; tốc độ nhanh không phải bằng chứng dùng LLM.

## 5. Hướng ưu tiên H27 — CHƯA TRIỂN KHAI

**Một thay đổi:** đưa bốn raw LocalTargetRisk24 vào **duy nhất nhánh Offset XGBoost** để kiểm tra tương tác với risk/flags/categories. NB24 đã có tín hiệu ở smoother; đây là phép thử khác về vị trí sử dụng feature. Chưa có kết quả, không hứa điểm 0,95240.

Giữ NB24 làm anchor; giữ weights, smoother 128, L1 margins và năm nhánh L2 khác. Refit hai nhánh A/B có đối chứng trong cùng môi trường:

1. **Arm A:** input gốc D03 + EDA13 + Ext36 + AtomicV2.
2. **Arm B:** cùng input A, thêm **4 raw global LocalTargetRisk24**. Không thêm 20 hat bases, H25 context hoặc H26 averaging.
3. Giữ cùng fit rows/y, device, packages, seeds, hyperparameters và base_margin. Tạo D03/EDA/Ext36 một lần cho hai arms trong mỗi scope. LocalRisk cross-fit hoàn toàn trong outer fit, không dùng query labels.
4. Ghép **z_candidate = z_NB24 + 0.24 × (z_XGB_B − z_XGB_A)**. Train cả control A cùng B để đo delta trong cùng môi trường; không gán chênh lệch với XGB cached khác môi trường cho riêng feature.
5. OOF giữ đúng Outer3/ID/nhãn; full refit test riêng. Dùng lại L1 cache19. Default CSV giữ NB24 nguyên byte; candidate xuất riêng.

Đọc lại `fit_predict_offset_xgb` và `DEFAULT_XGB_OFFSET_PARAMS` trong SOURCES['layer2_core'] nhúng ở NB19. Caller19 dùng seeds **(8337, 2026, 42)**, n_jobs 6, device cuda khi FULL có GPU. Params gốc: 224 trees, learning_rate .025, depth 3, max_bin 512, min_child_weight 35, lambda 40, alpha 1.5, subsample .90, colsample .85, hist, binary:logistic. Helper chuyển base_margin sang float32, predict output_margin rồi lấy trung bình seeds. Không tune depth/lr/iterations trong cùng thí nghiệm thêm feature.

Giới hạn của giả thuyết: feature có thể trùng thông tin exactTE/Ext36; thêm cột có thể làm thay đổi column sampling. Ba seeds paired giúp kiểm tra độ ổn định, chưa tách hoàn toàn tín hiệu khỏi hiệu ứng thêm cột. Ext36 đã có velocity/amount residuals và multiscale TE; không gọi chúng là feature mới.

Gate đề xuất đăng ký **trước kết quả, so NB24**: pooled ≥15ppm, macro ≥10ppm, ít nhất 2 folds dương, worst ≥−25ppm, delta logloss ≤2e−6, delta AP ≥−1e−4. Theo dõi drift của control A so cached XGB cũ. Nếu không qua, giữ NB24; không tiếp tục quét biến thể dựa vào Public.

Đây là đề xuất cho chat mới. **NB27 chưa được tạo hoặc smoke/train.** Kiểm lịch sử trước khi triển khai; nếu đã có cùng giả thuyết thì đọc và dùng lại.

## 6. Source, dependency và quy tắc chạy

Đọc **AGENTS.md**, **START_HERE.md** và bàn giao này. Source chính:

- `notebooks/19_Experimental_SmootherL2_320.ipynb`: SOURCES gm_core/layer2_core/stage_d_models.
- `outputs/19_smoother_l2/runtime19.py`: fit_common tạo D03/EDA13/Ext36/atoms rồi gọi XGB.
- `outputs/24_local_risk/local_target_risk.py`: encoder đã kiểm tra.
- `notebooks/24_Experimental_LocalTargetRisk.ipynb`, `outputs_kaggle/results_h24.zip`: anchor NB24.

Local chỉ CPU/smoke_inputs, một seed 42, tối đa 4.096 train/512 test, hai folds, số vòng nhỏ, cap threads, tối đa 300 giây. **Runner thật là notebooks/run_smoke.py; không có root run_smoke.py tại lần kiểm cuối.** FULL chỉ Kaggle. Không chạy notebook tham chiếu nguyên bản/FULL trên local.

Bundled Python: `C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe`; dùng `-X utf8`.

Kiểm ngày 30/11: default env có NumPy/Pandas; SciPy ở **outputs/19_smoother_l2/local_deps**. Default chưa có sklearn/xgboost/lightgbm/torch/pytabkit/interpret. Cần tìm hoặc chuẩn bị dependency thật trước smoke thuật toán. Không proxy GBDT rồi ghi PASS. Smoke19–26 dùng cached L1/sáu nhánh proxy đã khai báo; feature/optimizer24–25 hoặc inference26 chạy thật. Metric proxy không dùng chọn mô hình thắng.

Nếu chỉ thử XGB, tránh kéo theo import/train MLP/EBM không cần thiết khi load nguyên core. Tách helpers theo đúng source/hash và kiểm behavior. Ext36 thật cần LightGBM auxiliary regression; không âm thầm bỏ nó. SMOKE một seed 42/vòng nhỏ; FULL giữ ba seeds/params gốc cho cả A/B.

Người dùng tự gắn input, chạy Kaggle, đưa ZIP về và submit. **Không Kaggle API/CLI/browser/push/token.** Giữ originals; chỉ làm trong notebooks/outputs/reports, fixture nhỏ trong smoke_inputs phải ghi rõ. Mỗi lượt một giả thuyết, một thay đổi, một notebook độc lập; đăng ký log trước chạy. Chạy lại từ process mới, đọc lại CSV, kiểm ID đầy đủ/duy nhất/thứ tự/schema/hữu hạn/[0,1], phân biệt real/proxy/NOT_RUN. Không dùng smoke để chọn winner.

Không spawn subagent trừ khi user hoặc instruction áp dụng yêu cầu rõ. Không có independent reviewer mới cho NB24–26.

## 7. Những hướng không lặp nguyên cấu hình

- NB19 penalty 320, NB20/21 rank 20, NB23 risk-conditional smoother, NB25 thêm context chưa qua gate và NB26 reference averaging đã có kết quả.
- NB17 CQ12 đồng thời XGB/Cat: OOF +4.57ppm, Public candidate .95216 so control .95218/Champion gốc .95219; không promote. Xem `reports/17_Champion_CQ12_FULL_results_20261130.md`.
- V7.3 inner offset 3 → 5: stack .95129101 so .95127991, inner5 chỉ thắng 2/10 folds; không phải OOF của blend B.
- Đọc `PRIOR_EXPERIMENTS.md` và `NEW_RANKING_SIGNAL_EXPERIMENTS.md` trong `outputs/audit_final95237/source/research_s6e11_chatgpt_breakthrough/reports/` trước các hướng neighborhood/kNN, hard-pair, density nets, DigitCNN, model bank, conditional 2D grid, multiscale/coherence. Chúng đã được thử ở các cấu hình khác.
- Không trộn OOF 5/10 folds khác giao thức; không dùng test/full refit để tự tạo OOF; không dùng OOF outer fold khác chứa nhãn held hiện tại để fit residual.
- Không train lại L1 mất sáu giờ cho phép thử chỉ thay L2; không coi khớp mean/variance feature là mục tiêu ROC-AUC.

## 8. Tài liệu và artifact đọc tiếp

1. Bản bàn giao này, `AGENTS.md`, `START_HERE.md`.
2. `reports/experiment_log.md`, `reports/experiment_history.md`.
3. `outputs/24_local_risk/full_results_20261130/analysis_summary.json` và best CSV hash aa8… .
4. `outputs/25_context_risk/full_results_20261130/analysis_summary.json`.
5. `outputs/26_matched_reference/full_results_20261130/analysis_summary.json`.
6. Source và ZIP19/24/25/26 khi thiết kế H27.

Notebook cũ và ZIP gốc được giữ nguyên. Public do người dùng cung cấp; OOF được tính lại từ artifact từng dòng. Chat mới cần kiểm lịch sử, đăng ký rồi triển khai/smoke đúng AGENTS nếu tiếp tục H27.
