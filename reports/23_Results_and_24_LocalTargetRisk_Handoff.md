# NB23 FULL và bàn giao NB24 LocalTargetRisk

**NB24 FULL đã về:** người dùng xác nhận candidate24Public0,95239;OOF+22,893030ppm,
3/3folddương,qua toàn bộgate. CSVbest đãđược giữnguyênbyte. Bước tiếp theo là notebook25,
đối chứng chínhNB24. Xem [kết quả24 và bàn giao25](24_Results_and_25_ContextRisk_Handoff.md).
Các hướngdẫn24 bên dưới đượcgiữlàmlịchsử.

Người dùng đã xác nhận **`submission_h23_risk_atomic.csv` đạt Public0,95236**. Giữ Experimental gốc0,95237; **không promote NB23**. Notebook mới duy nhất của lượt này là **`notebooks/24_Experimental_LocalTargetRisk.ipynb`**,đã smoke-test,thử một cơ chế feature khác và không train lại nền.

## Kết quả NB23 tính lại

| Metric | Control160NB19 | Candidate23 | Delta |
|---|---:|---:|---:|
| OOFROC-AUC |0,950874787600|0,950875601501|+0,000000813901|
| LogLoss |0,044088765364|0,044089823043|+0,000001057679|
| Average precision |0,533926132381|0,533905802312|−0,000020330069|
| Brier |0,010691035077|0,010691578477|+0,000000543400|

Fold deltas+6,068228/−1,141149/−3,442716ppm;macro+0,494787ppm. Pooled+0,813901ppm thấp hơnngưỡng15ppm,macrothấp10ppm và2/3foldâm: **REJECT** đúng gate,không hạ gate vì Public chưa tăng. Khoảng95% có điều kiện fittedscores[−5,629616;+7,257419]ppm,không bao gồm bất định refit/selection/Private.

Phần label-free risk-conditional support mới không đem lại mức tăng đủ rõ. H24 quay lại control160NB19; **không giữ block23 rồi thêm tiếp cột**. Trong nhóm0deltaAUCnộinhóm−2,524615ppm,nhóm1+9,383054,nhóm2+1,524849,nhóm3−47,629906;chỉdùngchẩnđoán,khôngdùngđểchọnroutinghậunghiệm.

Public giảm0,00001 hiển thị soCSVExperimental gốc. Controltrainlại khác filegốc và chưa cóPublic;chưa thể tách toàn bộ chênhPublic thành tác dụng riêng của20feature23. Khôngcónhãntest,không dựđoánPrivate.

## Kiểm toàn bộ output23

Input `outputs_kaggle/results_h23.zip`:67.063.583byte,24members,143.104.528byte giải nén,SHA256fb3e586032de1c5d0a5d04ed89fca76d4ef5cd0b77b63b96bdc6ade9ff7422b9.

CRC/hash/source trùng notebook23,OOF699960/test299984,ID/y/fold/group/order/unique/finite/range vàbốnCSVsubmissionđềuhợplệ. SourceZIP chỉ đọc,khôngthựcthi. Controlmargin/correction160 khớpNB19;smootherNPZ128cột/coefs129đúng20cộtmớivà108cột/normalizationcũ. Công thức candidate-control=.24*(newcorrection-oldcorrection) khớp mọi dòng. AUC dùngrank-sum tínhđộclập vàLL/APtái tínhkhớp1e−12.

| File | SHA256 |
|---|---|
| submission_h23_risk_atomic.csv |bb49de48ab3a7f3a62c5967a9a1c42761d71c259551359f54b084d9eb56481fb|
| submission_control_reproduced.csv |c8f66e4f5ba662005b9d4e2eba7dc790b8e48530a48166077d7ea100872cd8e2|
| submission.csv và submission_original_experimental_095237.csv |ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe|

Runtime23ghi21,50/21,24/21,53/31,93giây cho baouter/fullrefit,tổng**96,20giây**. Là các khoảngscope đãghi,khôngwallclocktoànphiên. KhôngL1/GBDT/EBM/MLPfitmới. Đây làsốđo23,khôngcamkết24cùngruntime.

Audit `outputs/23_risk_atomic/analyze_full_h23.py`,processmới,exit0≈13,05s;chỉđọcartifact,khôngFULLtrainlocal. MappingPublicđược cậpnhật sau xácnhậnCSVcủauser,khôngtính/đổimetricđểfitPublic. Artifacttrong `outputs/23_risk_atomic/full_results_20261130/`:analysis_summary.json,archive_member_hashes.csv,recomputed_fold_metrics.csv,smoother_diagnostics.csv,group_diagnostics.csv,submission_integrity.csv.

## NB24 thay đổi gì và vì sao

**Giả thuyết:** tần suất một giá trị lặp lại chưa cho biết fraudrisk của nó. H24 đo mức rủi ro ở điểm exact so với các giá trị gần đó, dùng nhãn đã cô lập trong phần fit. D03đã cóexactTEco vềpriorchung; cơ chế mới dùnglocal-neighborhoodprior vàcontrastlogodds. Đây làgiảthuyết cầnkiểm,khôngbằngchứngđãtìmrathôngtincảithiệnPublic.

Vẫn bốntrườngamount/hours/distance/balance vàradiuscent25/10/10/100. Với nref fit:

1. p0=(fraudref+0.5)/(nref+1).
2. pnear=(fraudnear+alpha*p0)/(countnear+alpha),alpha=200*nref/466640.
3. pexact=(fraudexact+beta*pnear)/(countexact+beta),beta=40*nref/466640.
4. contrast=clip(logit(pexact)−logit(pnear),−3,+3). Center không tính trongneighbors;unknownexactnhận0.

Priors được chốt trước FULL;khôngquétalpha/beta/tỷlệtheoPublic. Bốncontrastqua5fixedhatbasis=20cột,appendvào108cộtsmoothergốc. Giữ L1margins,sáubranches,weights,optimizer,penalty160 vàcorrectionweight.24. Không dùngriskgrouplàmrouter,khôngtrainriêngnhóm0,khôngNN/LLM/API/externaldata.

Vì feature dùng nhãn, **trainfeaturescross-fit5innerfoldFULL/2SMOKE**,assignmentpermutationseed2026FULL/42SMOKE,khôngyđểchiafold. Feature của mộtinnerheldfold chỉ dùnglabelinnerfit. Không dùngL1residualsđểdựngmapvì cachedmargin của refrows có thể phụ thuộc nhãninnerheldgiántiếp. L1chỉlàmoffsetsmoothercuối nhưcontrol. Queryouterheld/testchỉđượcmaptừouterfit;khônglabelquery.

Old108normalizationgiữđúngcache;basisnormalizationmới chỉ fittrêncross-fittedtrainingfeatures. Technicaltestchứngminhđổicảnhãninnerheldfoldkhôngđổirawtargetfeaturescủafoldđó;khônggọiđâylàchứngminhđộclậpcủamọithửnghiệmđãchọnquaOOF.

Gateđăngký trong `reports/24_Local_Target_Risk_plan.md`:pooled≥15ppm,macro≥10ppm,≥2folddương,worst≥−25ppm,LLdelta≤2e−6,APdelta≥−1e−4. DữliệucầnbácbỏlàOOFmatchedID/fold/seedvàmetricseachfold. Nhãnđãxem/development,khôngholdoutmới/Privateclaim. OOFOuter3controlnàykhôngphảiOOFbaseline10foldhoặcblendB;A/B/CSVExperimentalgốcgiữriêng.

## Chạy notebook24 trên Kaggle

Notebook: **`notebooks/24_Experimental_LocalTargetRisk.ipynb`**.

SHA256: `9e96bddb6a32fb512e719dfdfbd9eddb982849d43b7fed43b36e5831772b1806`.

1. Chọn **CPU/AcceleratorNone**;dependenciesnumpy,pandas,scipy. Không cầnGPU.
2. Gắn **competition playground-series-s6e11 + OutputNB19 đã xong hoặc results_h19.zip**. NB20/21/23ZIPkhôngcóđủL1fitmarginđểdùngthay19. KhôngcầnZIP95.237riêng.
3. GiữMODEAUTO,DATA_DIRNone,CACHE_INPUTNone rồiRunAll. Nếu nhiều cacheinput,điềnCACHE_INPUTtrỏchínhZIP19hoặcthưmụccóruns/vàCSVgốccủa19.
4. Đầu log: `H24 CPU: cross-fitted local target-risk features; ONLY small smoother training; NO LLMs.` Không trainL1/GBDT/EBM/RealMLP;chỉbảngđếmnhãn vàbốnsmoother128cột. ChưađoruntimeFULL24.
5. Tải **`/kaggle/working/h24_local_risk/results_h24.zip`** về `outputs_kaggle/` trước khi chọnsubmit.

Files:

- **`submission_h24_local_risk.csv`**: candidate mới đểreview.
- `submission_control_reproduced.csv`: control160dùnglại.
- `submission.csv`: nguyênbyteExperimentalgốc0,95237.
- **`submission_decision.json`**: nếuaction=`KEEP_ORIGINAL_DO_NOT_SUBMIT_CANDIDATE`,khôngkhuyếnnghịnộpcandidate. Nếuqua developmentgate,action=`REVIEW_CANDIDATE_BEFORE_SUBMIT`,vẫncầnreviewOOFvàkhôngbảođảmPublic/Private.

Thiếucache/cấuhìnhsaibịpreflightchặntrướcfit,khôngtựtrainnền. NPZghiencoder_fit_id/encoder_inner_fold;feature_schema ghiinnerfold/seed/labelsourceđểkiểmđúngphạmvi. CandidatechỉxuấtkhiOOF/testđủ. Khôngtựpush/submit.

## Smoke đã chạy và giới hạn

Lệnh cuối:

```powershell
& 'C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 'outputs/24_local_risk/verify_and_record.py'
```

Scriptgọi `notebooks/run_smoke.py notebooks/24_Experimental_LocalTargetRisk.ipynb --timeout300` trongprocessCPU mới. Exit0,runner≈2,23s,2048trainthật/34fraud,512testthật,2outerfold/2innerfold,seed42,2threads.

- **Chạy thật:** LocalRiskMap/CrossFittedLocalRisk,AtomicV2,basis20,optimizer128,cachesource/IDguard,OOF/CSV/ZIP/decisionexports.
- **Proxy:** cachedL1vàsáubranches từfixturecũh23_nb19_matched_smoke.zipnguyênbyte. AUCsmokekhôngphảnánhfullmodel,khôngdùngchọnwinnerhoặctuning.
- **PASS:** innerheldlabelinvariance,assignmentkhôngy,innerreference-rebuild,reference-labelsignal,querybatch/permutation,unknownneutral,singleclassreferencefinite,clip,querylabelrejected;108cộtnormcũidentical,candidateformula,encoderinnerassignment/decisionreadback,bốnCSV512IDschema/sample/order/unique/range/finite,OOF2048ID/ycoverage,defaultbytefixture,ZIPCRC.
- **PASS:** wrongcachekhôngtớifitter/khôngCSV,missingarraypreflight,FULLngoàiKagglechặn,noLLMscan,khôngimportestimatorsnặng. Read-onlymanifestZIP19thậtxácnhậnbốnscopestươngthích,khôngchạyFULL24local.
- LầnsmokeđầupháthiệntêngóiZIPcònresults_h23dotemplate;đãsửathànhresults_h24vàchạylạitừđầu. Khôngđổifeature/priors/gatevìmetricproxy. SMOKEkhônginbảngqualityđểtránhlẫnvớiFULL;metricvẫnđượclưuđúngnhãnSMOKE_NO_MODEL_SELECTION.
- **NOT_RUN:** FULL24Kaggle,inner5FULL,lợiíchROC-AUCthật,Public/Private24,viewerUIvàreviewerđộclậpmới. Khôngsửa19/20/21/23hoặcZIPgốc,khôngKaggleAPI/CLI/browser/push/submit.

Records `outputs/24_local_risk/smoke_verification.json`,smoke_stdout.txt,smoke_stderr.txt,build_manifest.json. Source `local_target_risk.py`,`runtime24.py`;builder `build_notebook24.py`. Outputsmoke `outputs/smoke/24_Local_Risk/`. Một notebook được bàn giao,khôngmởbankmodelhoặctuninghàngloạt.
