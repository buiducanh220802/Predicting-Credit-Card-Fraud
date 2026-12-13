# NB24 đạt 0,95239 và notebook25 thử thêm ngữ cảnh

**Kết quả25đãvề:** userxácnhậncandidate25Public0,95239;OOF+8,463681ppmvs24,
khôngqua15ppm vàCIchứa0,INCONCLUSIVE. Giữ24. Khôngđủbằngchứngnóimọihướngprocessingkịchtrần.
Xem [đánhgiákịchtrầnvàbàngiao26](25_Results_Ceiling_Assessment_and_26_Handoff.md).
Các hướngdẫn25bên dưới làlịchsửbàngiao.

Người dùng xác nhận **`submission_h24_local_risk.csv` đạt Public 0,95239**. ZIP Version2 có source trùng bản đã bàn giao, và tính lại độc lập xác nhận NB24 qua toàn bộ gate development. Giữ NB24 làm mốc cho lượt tiếp theo; CSV Experimental gốc0,95237 và hai mốcA/B lịch sử vẫn giữ riêng.

Notebook mới duy nhất: **`notebooks/25_Experimental_ContextLocalTargetRisk.ipynb`**, đã smoke-test. NB25 bổ sung một block feature theo ngữ cảnh và so trực tiếp với NB24; chưa có kết quả FULL để khẳng định tăng thêm.

## Kết quả NB24

| Metric | Control160 từ NB19 | NB24 | Delta |
|---|---:|---:|---:|
| OOF ROC-AUC |0,950874787600|0,950897680630|**+0,000022893030**|
| LogLoss |0,044088765364|0,044083985016|−0,000004780348|
| Average precision |0,533926132381|0,533965663634|+0,000039531253|
| Brier |0,010691035077|0,010690545919|−0,000000489158|

| Outer fold | Control AUC | NB24 AUC | Delta ppm |
|---|---:|---:|---:|
|0|0,952539615146|0,952553972368|+14,357221|
|1|0,950282076608|0,950313913548|+31,836940|
|2|0,949822725325|0,949843023706|+20,298381|

Pooled+22,893030ppm,macro+22,164181ppm,3/3fold dương. Các điều kiện pooled15ppm,macro10ppm,≥2fold dương,worstfold,LL vàAP đều đạt. Quyết định **KEEP_FOR_FURTHER_VALIDATION** được tái tạo đúng, không đổi gate sau khi nhìn kết quả.

Khoảng95% paired trên prediction đã fit:[+5,904996;+39,881065]ppm. Nhãn development đã được xem qua nhiều lượt, các tập fit chồng lấp; khoảng này không bao gồm bất định chọn mô hình/refit và không chứng minh Private sẽ tăng. Public hiển thị cao hơn Experimental gốc20ppm. Control train lại chưa có Public, nên không quy toàn bộ chênh Public với file gốc cho riêng block feature.

Chẩn đoán AUC nội nhóm CVV/riskflags:nhóm0+57,491110ppm,nhóm1+67,857488,nhóm2+1,175943,nhóm3−6,439081. Các delta nội nhóm không cộng thành delta pooled; không dùng bảng này để chọn routing hoặc trọng số hậu nghiệm. H25 dùng các context có sẵn trong ATOM_FIELDS,không chọn context bằng bảng này.

## Toàn bộ ZIP24 đã được kiểm

Input:`outputs_kaggle/results_h24.zip`,69.004.656byte,26members,146.963.069byte giải nén. SHA256:

`f8a310a19ed9050dd8bc53c2b419ff453b24f05eb9d0ce5f9756060a08221134`.

Đã kiểm CRC,hash mọi member,source nhúng trùng notebook24,source parentNB19,OOF699960/test299984,ID/y/fold/riskgroup/order/unique/finite/range. Inner assignment5foldseed2026 được dựng lại từ permutation không dùng nhãn và khớp mọi scope. Coefs128cột,108cột cũ/normalization,formula candidate-control và source encoder đều đúng. AUC tính lại bằng rank-sum,LL/AP/Brier độc lập; sai khác metric trong1e−12.

Candidate24 SHA256:

`aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709`.

Bản sao nguyên byte được giữ tại **`outputs/24_local_risk/full_results_20261130/submission_nb24_public_095239.csv`**. Không tạo lại CSV này qua phép tính số học. `submission.csv` trong ZIP24 vẫn là Experimental gốc SHAebe92e9d…; người dùng đã xác nhận file nộp0,95239 là candidate24.

Thời gian ghi trong bốn scope:17,86/18,56/17,96/26,82giây,tổng**81,21giây**. Đây là tổng khoảng scope,không wall-clock toàn phiên. Không có fit model nền. Không lấy số này làm cam kết runtime25.

Audit chỉ đọc artifact,không fit model hoặc chạy FULL local. Lệnh bundledPython-Xutf8 `outputs/24_local_risk/analyze_full_h24.py`,exit0≈19,82s. Artifact trong `outputs/24_local_risk/full_results_20261130/`:analysis_summary.json,archive_member_hashes.csv,recomputed_fold_metrics.csv,smoother_diagnostics.csv,group_diagnostics.csv,submission_integrity.csv và CSV best được bảo toàn.

## NB25 thử gì

NB24 đo rủi ro cục bộ của một giá trị số trên toàn bộ phần fit. H25 kiểm tra xem rủi ro còn khác nhau theo các context đã có trong AtomicV2 hay không:

| Giá trị số | Context cố định | Radius trên lưới cent |
|---|---|---:|
| amount_usd | merchant_category |25|
| hours_since_last_txn | txn_count_last_24h |10|
| distance_from_home_km | is_foreign_transaction |10|
| account_balance_usd | card_type |100|

**Đúng một thay đổi:** thêm4context target-risk innovations×5fixedhatbasis=20cột vào128cộtNB24,thành148. Giữ toàn bộ128cột và normalization cũ,L1margin,sáubranches,weights,penalty160,optimizer vàcorrectionweight0,24. Chỉ refit smoother mở rộng,không fit lại baseline24 hoặc model nền. Không giữ block23 đã bị loại,không quét weights/priors/radii.

Prior cho contextg dùng thống kê của các nhóm khác,loại g. Neighbor prior cho g chia sẻ thông tin với các nhóm khác; posterior ở điểm exact được co về prior đó. Feature là chênh log-odds posterior với prior,clip±3. Center không nằm trong neighbors;unseen context/exact và trường hợp chỉ có một context nhận0. Alpha200/beta40×n/466640 giữ NB24. Chi tiết phương trình trong `reports/25_Context_LocalTargetRisk_plan.md`.

Training encoding cross-fit5innerFULL/2SMOKE,đúng assignment của24,không dùng nhãn để chia fold. Hàng innerheld không đóng góp nhãn vào reference của nó. Query outerheld/test chỉ dùng map từ outerfit. Không dùng L1 residuals hoặc nhãn test để tạo bảng. Không dùng ID làm feature,không routing/train riêng nhóm,không LLM hoặc dữ liệu ngoài.

Đối chứng chính của25 là **OOF/candidate NB24 đã kiểm**. Gate15ppm pooled,10ppm macro,≥2fold dương,worst≥−25ppm,deltaLL≤2e−6,deltaAP≥−1e−4 áp dụng **vsNB24**,không chỉ cần thắng mốc19 yếu hơn. So19 được lưu làm tham chiếu. A/B/OOF10fold vàCSVExperimentalgốc vẫn riêng,chưa có matchedOOF để chấm trực tiếp các mốc đó.

## Chạy NB25 trên Kaggle

Notebook: **`notebooks/25_Experimental_ContextLocalTargetRisk.ipynb`**.

SHA256:`1bf2742e4cf9459f504740f6bd220b656fa74789370f03dfeb9c1a0691b868ec`.

1. Chọn **CPU/AcceleratorNone**. Dependencies:numpy,pandas,scipy.
2. Gắn **ba input**:competition playground-series-s6e11,OutputNB19 hoặc results_h19.zip,**và** OutputNB24 hoặc results_h24.zip. Cần cả19và24:19 có margin fit/model nền,24 có smoother128 và baseline0,95239.
3. GiữMODEAUTO,DATA_DIRNone,CACHE19_INPUTNone,PARENT24_INPUTNone rồiRunAll. Nếu nhiều cacheinput,điền hai đường dẫn CACHE19_INPUT/PARENT24_INPUT ở cell cấu hình.
4. Đầu log:`H25 CPU: frozen NB24 baseline; ONLY context encoding + 148-column smoother; NO LLMs.` Chỉ fit bảng đếm và bốn smoother148;khôngL1/GBDT/EBM/RealMLP/GPU. Chưa đo FULL25.
5. Tải **`/kaggle/working/h25_context_risk/results_h25.zip`** về `outputs_kaggle/` trước khi chọnsubmit.

| File output25 | Ý nghĩa |
|---|---|
| **submission_h25_context_risk.csv** | Candidate25 mới để review |
| **submission.csv** | Giữ nguyên byte **NB24 Public0,95239** |
| submission_nb24_public_095239.csv | Cùng CSV best24 |
| submission_control_nb24.csv | Cùng CSV best24,đối chứng |
| submission_original_experimental_095237.csv | Experimental gốc0,95237 được giữ riêng |
| submission_decision.json | KEEP_NB24_DO_NOT_SUBMIT_CANDIDATE nếu không qua gate;qua gate vẫn cần review |

Thiếu/sai source hoặc thiếu model parent thì dừng trước fitter;không tự train lại nền. CSVcandidate chỉ xuất khi OOF/test hoàn chỉnh. Không tự push hoặc submit. FULL yêu cầu parent24CSV đúng SHAaa8…đã xác nhận,không tự chọn bản có tên giống nhưng dự đoán khác.

## Xác minh local đã chạy

```powershell
& 'C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 'outputs/25_context_risk/verify_and_record.py'
```

Script chạy notebook qua `notebooks/run_smoke.py --timeout300` trong processCPU mới. Exit0,runner≈1,81s,2048trainthật/34fraud,512testthật,2outer2innerfold,seed42,2threads.

- **Thật:** AtomicV2,global targetencoder24 giữ nguyên,contextencoder25,basis,smoother148,source/cache/IDguard,OOF/CSV/ZIP/decisionexports.
- **Proxy:** cached L1 và sáu branches;parent24smoke được tạo từ những margin proxy đó. Không dùng AUCsmoke để chọnwinner hoặc suy lợi íchFULL.
- PASS:innerheldlabelinvariance,cùng innerassignment24,globalfeaturesunchanged,batch/permutation,unknowncontext/exactneutral,singlecontextneutral,singleclassfinite,reference-labelsignal,querylabelrejection.
- PASS:128cột/normalization cũ và encoderassignment trùng cache;baselineOOF/test bằng chính xác các vector24;formula delta=.24*(correction25−correction24);5CSV512ID đúngsample/order/schema/unique/range/finite;default/control/best24 trùng byte parent fixture,OriginalExperimental riêng không đổi;ZIPCRC và decisionJSONreadback.
- PASS:wrongparent source không tới fitter/khôngCSV,missingparentmodelguard,FULLngoàiKagglechặn,noLLMscan/không import estimatornặng. Chỉ đọc manifest của hai ZIP19/24 thật và hash best24 để kiểm input contract,không chạy FULL25 local.
- **NOT_RUN:** FULL25/inner5FULL,lợi ích ROC-AUC thật,Public/Private25,viewerUI vàreviewerđộclậpmới. Không đổi notebook19/20/21/23/24 hoặcZIPgốc,khôngKaggleAPI/CLI/browser/push/submit.

Fixture19 dùng `smoke_inputs/h23_nb19_matched_smoke.zip`;fixture24copy nguyên byte từsmoke_results_h24.zip thành `smoke_inputs/h25_parent24_smoke.zip`,cóhashmanifest riêng. Không tạo score/nhãn mới để giả lập hiệu quả.

Records:`outputs/25_context_risk/smoke_verification.json`,smoke_stdout.txt,smoke_stderr.txt,build_manifest.json;sourcecontext_target_risk.py vàruntime25.py,builderbuild_notebook25.py. Outputsmoke trong `outputs/smoke/25_Context_Risk/`. Một notebook bàn giao trong lượt này.
