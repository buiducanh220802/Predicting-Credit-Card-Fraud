# Kết quả NB21 và notebook23 thử một block feature mới

**Cập nhật NB23FULL:** đã nhận output,candidate23Public0,95236theoxácnhậnngườidùng.
OOFchỉ+0,813901ppmvà2/3foldâm,REJECT. Không promote23. Xem
[kết quả23 và notebook24](23_Results_and_24_LocalTargetRisk_Handoff.md) cho bước tiếp theo.
Các hướngdẫn23 bên dưới là lịch sử bàn giao.

Đã nhận và kiểm `outputs_kaggle/results_h21.zip`. Quyết định: **không khuyến nghị submit candidate21; dừng hai cấu hình rank20 đã thử, giữ Experimental gốc0,95237**. Đồng ý chuyển ưu tiên sang biểu diễn/đặc trưng từ dữ liệu gốc, với đối chứng OOF rõ ràng. Không thể bảo đảm thêm feature sẽ tăng Public.

## NB21 không khắc phục được mức giảm NB20

| Phương pháp | OOF ROC-AUC | Delta so control160, ppm |
|---|---:|---:|
| Control160 dùng lại từ NB19 |0,950874787600|0|
| NB20 globalrank20 |0,950860284044|−14,503555|
| NB21 conditionalrank20 |0,950858090624|**−16,696975**|

NB21 còn giảm2,193420ppm soNB20. Delta từngfold socontrol là−25,036475/−4,769891/−20,784366ppm; cả bafold đều âm. SoNB20 chỉ1/3fold dương. Không qua gate và điều kiện không giảm control, quyết địnhREJECT của notebook được tính lại đúng.

ZIP21:55.327.246byte,15members,129.707.237byte giải nén,SHA256517e4f868c4edb4087d760f874ffb2d8ecf1bf9bebb07d1fecbfe9dab60b2755. Đã kiểmCRC/hash source trùng notebook21,parentZIP20/hashmanifest,OOF699960/test299984,ID/y/fold/riskgroup và bốnCSVsubmission đúngschema/order/range/unique. Source input chỉ đọc, không thực thi. Tính lại conditionalrank bằng NumPy theo từng heldbatch/riskgroup vàtest riêng; sai sốlogitmax2,3892e−13. Metric tính độc lập khớp trong1e−12. CandidateSHA ab918461cdfddf8e6de131b4820f7c82a2756800647f865ac275e3d071e0c1e2. `submission.csv` giữnguyênbyteExperimental ebe92e9d… . Chưa có Public21, không suy Private từOOF.

Lệnh audit: bundledPython-Xutf8 `outputs/20_21_rank_research/analyze_full_h21.py`,processmới,exit0≈32,76s. Script đầu cần sửa tên biến source thànhWORKER_SOURCE,sau đó chạy lại từđầu. Đây là phân tích artifact đã trả về,khôngtrain hoặc chạyFULLnotebooklocal. Kết quả trong `outputs/20_21_rank_research/h21_full_results_20261130/`:analysis_summary.json,archive_member_hashes.csv,recomputed_fold_metrics.csv,submission_integrity.csv,group_metrics.csv.

## Vì sao hướng feature đáng thử

Rank20 chỉ đổi thứ tự các dự đoán đã có; XGB vốn nằm trong ensemble. Thêm một biểu diễn phù hợp có thể giúp mô hình đọc quan hệ của dữ liệu mà cột hiện tại chưa thể hiện rõ. Tuy vậy, lịch sử đã có CQ12,interactiongrid,multiscale/coherence và nhiều đặc trưng khác không đủ lợi ích. Không thêm hàng loạt feature hoặc khẳng định chúng tốt trước OOF.

NB23 nhắm đúng khoảng trống từ code đã đọc: AtomicV2 có mức nổi của giá trị exact so với vùng quanh nó và contrast theo merchant/count/foreign/card, nhưng smoother chưa có contrast theo **nhóm tổng hợp CVV/riskflags**. Cùng một giá trị amount,hours,distance,balance có thể có mức phù hợp khác nhau giữa các nhóm. Đây là giả thuyết cần bác bỏ bằng thực nghiệm,không dùng nhóm để train/routing riêng sau khi xemnhãn.

## Notebook bàn giao duy nhất

`notebooks/23_Experimental_RiskConditional_Atomic.ipynb`

SHA256: `c53b86f19e4312869563dee8e7d0dee27bb4ebc19761ee4fbab1cf7f6f3607d8`.

Đúng một thay đổi: thêm4riskconditionalatomiccontrasts, mỗi contrast qua5fixedhatbasis=20cột vàoSmoothDesign108cột. Giữ marginL1,sáubranches,weights,penalty160,optimizer gốc và correctionweight0,24. Chỉ fit smoother128cột trong baouter scopes và mộtfullrefit; không train lại L1/GBDT/EBM/RealMLP,khôngGPU/LLM.

Feature fit-only,khôngy/ID/queryđểdựngbảng;leave-one-out cho hàngfit. Contextg=2*(CVV>0)+anysixflags;fields/radii25/10/10/100cents và shrinkprior40*n/466640 nhưAtomicV2. Chuẩn hóa basis mới chỉ dùngfitrows. Unknownriskgroup nhậncontrast0. Mỗi query độc lập querykhác,không phụ thuộcCDF củabatch nhưrank20. Columns/normalization108cũ được kiểm tra và giữ đúngcache.

Đối chứng H23 là **control160 từ NB19**, khôngcandidate320 hoặcrank20. OOF matched cùngIDs/folds/seeds và cachefit/query tách biệt. FULL không dùngtest/fullrefit đểtạoOOF. Gate đã ghi trước chạy trong `reports/23_Risk_Conditional_Atomic_plan.md`:pooled≥15ppm,macro≥10ppm,≥2fold dương,worst≥−25ppm,deltaLL≤2e−6,deltaAP≥−1e−4. Nhãn làdevelopment đãxem,khôngholdoutmới/chứngminhPrivate. OOFOuter3 khôngphảiOOF củaA/B hoặcCSVExperimentalgốc; giữ cácmốcriêng.

## Cách chạy trên Kaggle

1. Import notebook23 ở trên. Chọn **Accelerator:None/CPU**; numpy,pandas,scipy cần có. Notebook không import estimator nặng hoặc gọiLLM. Kaggle thường đã có các package này; nếu thiếu, notebook báo tên dependency và dừng.
2. Gắn **competition playground-series-s6e11 + results_h19.zip đã chạy xong** hoặc OutputNB19 đầy đủ córuns/vàCSVExperimentalgốc. NB20/21ZIP không có đủ marginfit để làminput23. Không cần ZIP95.237 riêng.
3. GiữMODEAUTO,DATA_DIRNone,CACHE_INPUTNone rồiRunAll. Nếu nhiều cacheinput, điềnCACHE_INPUT trỏZIP19 hoặc thư mục gốc chứaruns/ của19. Bảnzip19trongworkspace đã được kiểm manifest bốn scopes,khớp source/runtime của23; chưa chạy FULL23.
4. Đầu log phải có `H23 CPU: ONLY small smoother training; reuse NB19 L1 and all six branches; NO LLMs.` Mỗi scope in dòng `ONLY smoother ... 128 columns; no heavy training`.
5. Tải **`/kaggle/working/h23_risk_atomic/results_h23.zip`** về `outputs_kaggle/`. File thử mới là **`submission_h23_risk_atomic.csv`**. `submission.csv` vẫn nguyênbyteExperimentalgốc0,95237. KiểmZIP/OOF trước khi chọnsubmit.

Thiếu hoặc sai sourcecache thì dừng trướcfit; không tự dựngnền. Preflight yêu cầu đủ l1_predictions/common_branches/smoother160 của mọi outer/fullrefitscope. CSVcandidate chỉ xuất khiOOF/testđầyđủ. Không hứa số phútFULL từthời giansmoke; sốfit nặng nhiều giờ đã được loại khỏi notebook này.

## Xác minh local đã chạy

Lệnh:

```powershell
& 'C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 'outputs/23_risk_atomic/verify_and_record.py'
```

Script gọi `notebooks/run_smoke.py notebooks/23_Experimental_RiskConditional_Atomic.ipynb --timeout300` trong processCPU mới. Lần cuốiexit0,runner≈2,48s,2048trainthật/34fraud,512testthật,2fold,seed42,2threads.

- Chạy thật: AtomicV2,bốncontrastmới,20hatbasis,optimizerBernoulli128cột,3smokescopes(2outer+fullrefit),cache/source/IDguard,OOF/CSV/ZIPexports.
- Proxy giữ nguyên từfixtureNB19: L1margins vàsáu modelbranches. **Không dùng AUCsmoke để chọnwinner hoặc ước tính lợi íchFULL.**
- PASS: LOO so với dựnglạibảngbỏmộthàng,querybatchinvariance,permutation,unknowngroupneutral,chặncộtnhãn;108cột/means/scalescũ trùngcache;candidate-control=.24*(newcorrection-oldcorrection);đọclạibốnCSV512IDđúngsample/order/unique/range/finite;OOF2048IDs/nhãnđúng;ZIPCRC;defaultsubmissiontrùngbytefixture.
- PASS: sai runtime không tới fitter/khôngxuấtCSV;thiếucachearraysbịpreflightchặn;FULLngoàiKagglebịtừchối;scanimports khôngLLM/estimatornặng. Chỉ đọcmanifestZIP19thật xácnhậnbốnscopes tươngthích,khôngchạythửnghiệmFULLlocal.
- Lần smoke đầu bịchặnvìfixturecũcóhaiphiênsourcekhácnhau. Đãtạofixture riêng `smoke_inputs/h23_nb19_matched_smoke.zip`,chỉcopyđúngbaSMOKEscopekhớp fingerprint từfixturecũ;giữnguyên bảncũvàguardFULL. Khôngsửa score hoặcnhãn,khôngmôphỏngOOFmới.
- NOT_RUN: FULL23Kaggle,lợiíchROC-AUCthật,Public/Private23,viewerUIvàreviewerđộclậpmới. Khôngsửa19/20/21hoặccácZIPgốc,khôngKaggleAPI/CLI/browser/push/submit.

Records: `outputs/23_risk_atomic/smoke_verification.json`,smoke_stdout.txt,smoke_stderr.txt,build_manifest.json. Outputsmoke: `outputs/smoke/23_Risk_Atomic/`. Source/builder:runtime23.py vàbuild_notebook23.py cùng thư mục23. Một notebook được bàn giao trong lượt này; không mở thêm bankmodel hoặc tuning.
