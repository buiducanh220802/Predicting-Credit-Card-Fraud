# NB25: chưa chứng minh kịch trần, nhưng lợi ích của nhánh hiện tại đang giảm

**NB26 FULL đã về:** OOFgiảm4,638791ppmvs25,3/3foldâm,REJECT;userbáoPublic0,95237.
GiữNB24Public0,95239vàdừngnhánhreferenceaveraging. Bảnchuyểnsangchatmới:
[HANDOFF sau NB26](HANDOFF_S6E11_AFTER_NB26_20261130.md),
vàprompt `NEXT_CHAT_PROMPT_AFTER_NB26.txt`. NB27làđềxuấtmột-nhánhXGB,chưatriểnkhai.

Người dùng xác nhận `submission_h25_context_risk.csv` đạt Public0,95239. Đó là candidate25 mới,không phải `submission.csv` được giữ nguyên từ24. Hai CSV24/25 khác nhau dù cùng điểm hiển thị.

**Kết luận vận hành:** giữ NB24 làm mốc chính. NB25 có tăng OOF nhỏ nhưng không qua gate;chưa đủ bằng chứng promote. Không có căn cứ kết luận mọi hướng xử lý dữ liệu hoặc mô hình đã đạt trần. Có dấu hiệu lợi ích giảm dần trong họ local-target-risk cộng vào smoother hiện tại.

Notebook mới duy nhất của lượt này là **`notebooks/26_Experimental_MatchedReference_Inference.ipynb`**:kiểm một chênh lệch đã đo được giữa cách trích feature lúc train và lúc suy luận,không thêm feature hoặc fit lại model.

## NB25 thực sự thay đổi kết quả thế nào

| Metric | NB24 | NB25 | Delta25−24 |
|---|---:|---:|---:|
| OOF ROC-AUC |0,950897680630|0,950906144310|**+0,000008463681**|
| LogLoss |0,044083985016|0,044084257372|+0,000000272356|
| Average precision |0,533965663634|0,533960313886|−0,000005349749|
| Brier |0,010690545919|0,010690777473|+0,000000231554|

| Fold | Delta AUC ppm |
|---|---:|
|0|+4,344198|
|1|+22,815150|
|2|−4,118285|

Pooled+8,463681ppm thấp hơn15ppm;macro+7,680354ppm thấp hơn10ppm. Hai fold dương, một fold âm. Các điều kiện worstfold/LL/AP đạt nhưng pooled/macro không đạt. Kết luận **INCONCLUSIVE**,không hạ gate sau khi thấy Public bằng nhau.

Khoảng95% paired có điều kiện trên các score đã fit:[−6,468165;+23,395526]ppm,chứa0. Nó không bao gồm bất định chọn mô hình/refit;nhãn development đã được xem nhiều lần,không phải holdout mới hay xác suất thắng Private.

Ở bước trước,NB24 tăng22,893030ppm so control19 và3/3fold dương. NB25 tăng thêm8,463681ppm so24,nhưng LL/AP/Brier hơi kém. Đây là dấu hiệu lợi ích biên yếu hơn trong **nhánh cụ thể này**,không phải quy luật rằng mọi feature tiếp theo sẽ vô ích.

## Vì sao cùng Public chưa chứng minh đã hết tín hiệu

Candidate25 SHA256:

`331191c06f781f34a7e56eb648965bfeeb2779edd9a0a302cc384f3f3bf4819b`.

NB24 SHA256:

`aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709`.

Trên299984IDtest:không có dòng xác suất nào bằng chính xác giữa hai CSV;Spearman0,999984640;mean absolute probability difference0,0000835564;max0,0158842. Top3000 thay7ID. Những con số này chỉ đo độ khác biệt đầu ra,không chấm được AUCtest.

Cùng điểm hiển thị có thể xảy ra khi khác biệt nhỏ không hiện ở độ chính xác đang hiển thị,hoặc thay đổi thứ hạng chưa làm đổi AUC của phần public. Không có nhãn public để phân biệt. Không dùng leaderboard5chữsố thập phân để suy Bayes limit hoặc số tín hiệu còn lại trong24cột.

AUC cũng không phải tỷ lệ dòng được phân loại đúng. Phần cặp fraud/nonfraud còn sai có thể chứa thông tin model chưa dùng và phần chồng lấp/nhãn nhiễu không thể sửa;dữ liệu hiện có chưa định lượng được hai phần đó. Không khẳng định có thể đạt một mức Public cụ thể cao hơn.

## Kiểm tra ZIP25 và phiên bản

Input:`outputs_kaggle/results_h25.zip`,79.126.228byte,29members,169.552.567byte giải nén. SHA256:

`6a21ff4b1aa7aa70977e2ffd8cfe7057d841c4f1c1cf7f12ab1833138cd9f2ab`.

Đã kiểmCRC/hash mọi member,sourceVersion2 trùng notebook25#1bf…,parent24 chính xác,OOF699960/test299984,ID/y/fold/inner5seed2026,fit/querykhônggiao nhau. Model149coefs/148cột,128cột/normalization cũ,encoderassignment và formula candidate25−24 đều khớp. NămCSV đúngsample/schema/order/unique/finite/range. Các default/control/best24 trongZIP25 trùng byte vớiCSVPublic24;OriginalExperimental0,95237giữ riêng.

AUC bằng rank-sum vàLL/AP/Brier tính lại khớp1e−12,gateđược tái tạo đúng. Không thấy lỗi CSV hoặc ghép nhầm baseline gây mức cải thiện nhỏ. Thời gian bốn scope ghi128,99giây,không model nền fit mới;không phải wall-clocktoànphiên.

Audit chỉ đọc artifact,không fit model hoặc chạy FULLlocal. Lệnh bundledPython-Xutf8 `outputs/25_context_risk/analyze_full_h25.py`,exit0≈13,17s. Artifact trong `outputs/25_context_risk/full_results_20261130/`:analysis_summary.json,archive_member_hashes.csv,recomputed_fold_metrics.csv,smoother_diagnostics.csv,group_diagnostics.csv,submission_integrity.csv,feature_distribution_diagnostics.csv.

## Một nút thắt xử lý dữ liệu chưa được thử

Source25 tạo feature train bằng5innerfold:reference của mỗi hàng train chỉ có80%outerfit. Khi suy luận validation/test,reference dùng100%outerfit. Alpha/beta đã scale theo n,nhưng ratio/log-odds/clip/hat là các phép phi tuyến nên không bảo đảm phân phối feature sẽ giống nhau ở hai cỡ mẫu.

Thống kê đã lưu xác nhận **SDquery/SDfit nằm0,889224–0,927341** ở4contextfeatures,cho cảbaouter scopes vàfullrefit. Featurequery cũng có dịch chuyển mean. Đây là quan sát,mới chỉ là giả thuyết về một nguyên nhân làm tín hiệu khó chuyển sang inference. Không chứng minh sự lệch này gây giảm AUC,và không có lý do tự cân chỉnh variance theoquery rồi gọi là cải thiện.

NB26 kiểm giả thuyết bằng phép đối chiếu giữ nguyên model;không thêm cột nữa để thử vận may.

## NB26 thay đúng một phần khi suy luận

Vẫn model25 với149tham số,148cột,normalization,priors,radii,L1offset,sáubranches vàweights nguyên vẹn. Chỉ thay **20contextquerybasis**:

- NB25:dùngcontextmaptừ100%outerfit.
- NB26:tínhbasis từ5innerreferencemaps,mỗi map80%outerfit,đúng loại reference đã dùng lúc train;rồi lấy trung bình **sau phép hatbasis**.

Vì smoother tuyến tính trênbasis,sự chênh lệch được tính bằng20coefs cuối đã lưu. 128cột cũ vàoffset triệt tiêu trong phép trừ,nên không cần dựng lạiL1/model nền/global128features hoặc fit bất kỳ optimizer nào.

`delta_context = ((mean_basis_inner − basis_full) / stored_context_scale) @ stored_context_coefs`

`candidate26_logit = stored25_logit + 0.24 * delta_context`

Mean-centering cũ triệt tiêu;không fit normalization trênquery. Mỗi query không ảnh hưởng feature của query khác. Cácmapchỉ dùngX/youterfit,khônglabelouterheld/test. Averaging giữ cỡ reference theo từngmap,nó **không đảm bảo** variance cuối hoặc AUC sẽ tốt hơn;đó là điều cần đo bằng OOF.

Đây không phải thử lạiL1inner3→5 hoặc bagging cây/mô hình từng thất bại:không đổi sốinnerfold,không fit lại model. Gatevs25 vẫn15ppm pooled/10ppm macro/≥2positive/worst≥−25ppm/LL≤2e−6/AP≥−1e−4,thêm không giảm AUCso24. A/B/OOF10fold vàfileExperimentalgốc vẫn riêng.

Nếu26không cho bằng chứng cải thiện,tạm dừng mở rộng cùng họ local-context+smoother. Một hướng khác có thể kiểm sau đó là đưa blockLocalTargetRisk24 đã xác nhận vào đúng một nhánhGBDT để học tương tác,vẫn reuseL1. Hướng đó **chưa được train hoặc chứng minh tốt hơn**;không đồng thời triển khai trong lượt này.

## Chạy NB26

Notebook:**`notebooks/26_Experimental_MatchedReference_Inference.ipynb`**.

SHA256:`dd4b1658485a8ad182a6af1915846b9159aa9626d79510aab3a7b632ebce0245`.

1. Chọn **CPU/AcceleratorNone**;cầnnumpy,pandas,scipy.
2. Gắn **competition playground-series-s6e11 + OutputNB25 hoặc results_h25.zip**. Chỉ cần25,không cần19/24 vì fitIDs/innerassignment/coefs/norm/scores/best24CSV đã nằm trong25.
3. GiữMODEAUTO,DATA_DIRNone,PARENT25_INPUTNone rồiRunAll. Nếu nhiềuinput25,điềnPARENT25_INPUT.
4. Đầu log:`H26 CPU: reference-table inference ONLY; ALL NB25 PARAMETERS FROZEN; NO MODEL FIT; NO LLMs.` Chỉ dựng lại counttables và suy luận;chưa đo thời gianFULL26.
5. Đem **`/kaggle/working/h26_matched_reference/results_h26.zip`** về `outputs_kaggle/` trước khi chọnsubmit.

Candidate mới:`submission_h26_matched_reference.csv`. `submission.csv` và`submission_nb24_public_095239.csv`giữNB24nguyênbyte. OriginalExperimental0,95237giữriêng. Nếu`submission_decision.json`ghi`KEEP_NB24_DO_NOT_SUBMIT_CANDIDATE`thìchưa khuyến nghị nộp26. Không tựsubmit.

## Smoke và giới hạn bằng chứng

Lệnhcuối:

```powershell
& 'C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 'outputs/26_matched_reference/verify_and_record.py'
```

ProcessCPU mới qua`notebooks/run_smoke.py --timeout300`,exit0,runner≈1,52s;2048trainthật/34fraud,512testthật,2outer/2innerreference,seed42,2threads.

- Thật:contextcounttables,per-reference nonlinearhatbasis,averaged fixed-coefficientdelta,source/ID/CSV/OOF/ZIP exports. Không optimizer/model training.
- Proxy:cácmarginL1/sáubranches vàparent model được fit trên những marginproxy từsmoke trước. Không chọnwinner hoặc ước tính lợi íchFULL bằng AUCsmoke.
- PASS:delta20cộttươngđương chênh hai dự đoán tuyến tính đầy đủ,referencegiốngnhau chozero delta,querybatch/permutation,unknownexactzero,reference sizes đúngtraining,querylabelrejection.
- PASS:SHA toàn modelparent149tham số giữ nguyên,20coefs/scales/means lấy đúngarrayparent,baseline25vectors bằng chính xácparent,formula logitdelta;4CSV512IDschema/sample/order/unique/finite/range;defaultbest24 vàOriginalExperimentaltrùngbytefixture;ZIPCRC;decisionJSONreadback.
- PASS:wrongsource không tớiinference/khôngCSV,missingmodelpreflight,FULLngoàiKagglechặn,noLLM. Technicaltests vẫn chạy khi monkeypatchoptimizer cũ thành hàm gây lỗi;runtime26 không gọioptimizer/estimator.fit.
- Chỉ đọc manifest/CSVhash củaZIP25thật để kiểminputcontract,không dựng counttablesFULLlocal. Fixture `smoke_inputs/h26_parent25_smoke.zip`copy nguyên byte từsmoke_results_h25.zip,cóhashmanifest,không tạo score hoặcnhãn mới.
- NOT_RUN:FULL26/inner5FULL,lợi ích AUCthật,Public/Private26,viewerUI/reviewerđộclậpmới. Khôngđổi19/20/21/23/24/25 hoặcZIPgốc,khôngKaggleAPI/CLI/browser/push/submit.

Records:`outputs/26_matched_reference/smoke_verification.json`,smoke_stdout.txt,smoke_stderr.txt,build_manifest.json. Source/runtime26.py,builder/build_notebook26.py. Outputsmoke `outputs/smoke/26_Matched_Reference/`. Một notebook mới được bàn giao.
