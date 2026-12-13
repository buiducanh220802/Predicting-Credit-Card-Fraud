# H25 — bổ sung rủi ro cục bộ theo ngữ cảnh, đăng ký trước khi train

NB24 đã tính lại độc lập:control1600.950874787600,candidate0.950897680630,delta+22.893030ppm,macro+22.164181ppm,3/3folddương(+14.357221/+31.836940/+20.298381). Qua toàn bộ gate15/10;LL/AP/Brier đều cải thiện. CIfixedscores95%[5.904996,39.881065]ppm,chỉdevelopmentđãxem,khôngPrivateclaim. Userxácnhận submission_h24_local_risk.csvPublic0,95239,SHAaa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709. SourceVersion2trùngbảnđãbàngiao. GiữbestCSVnàynguyênbytevàExperimentalgốc0,95237riêng.

Giả thuyết: localtargetrisk24 hiện gộp mọi context. Giá trị amount có thể mang rủi ro khác nhau theo merchant; tương tựhours/count,distance/foreign,balance/card. Cấu trúc context này lấy nguyên từATOM_FIELDS đã có,không chọn từPublichoặcquétOOF. Thêm target-risk innovation theo context có co rút có thể khai thác thông tin mà block toàn cục chưa biểu diễn.

**Đúng một thay đổi so với NB24:** thêm4contextualtargetriskinnovations×5fixedhatbasis=20cột vào128cộtNB24,thành148. Giữ nguyên108base+20globalrisk,normalization128cũ,marginL1,sáubranches,weights,penalty160,optimizer vàcorrectionweight0.24. Refitduynhấtsmoothermởrộng. Khôngtuneweights/priors/radii,khôngkếfeature23đãloại,khôngtrainriêngnhóm.

Contexts/radii cố định:amount|merchant_category25cent,hours|txn_count_last_24h10,distance|is_foreign_transaction10,balance|card_type100.

Với query có contextg và điểm exactx:

1. Thống kêglobal vàtheog lấy từreferencefitX/y. Trừ counts/sumy củag khỏi pooled để có reference**othergroups**,p0other=(sumyother+.5)/(nother+1). Nếu không cóothergroups hoặc contextchưathấythìfeature0.
2. p_other_near=(sumyothernear+alpha*p0other)/(nothernear+alpha),p_other_exact=(sumyotherexact+beta*p_other_near)/(notherexact+beta). Liftother=clip(logitp_other_exact−logitp_other_near,−3,3).
3. p_g_near=(sumygnear+alpha*p_other_near)/(ngnear+alpha). Prior exact cho g=sigmoid(logitp_g_near+liftother).
4. Posteriorgexact=(sumygexact+beta*priorgexact)/(ngexact+beta). Feature=clip(logitposteriorgexact−logitpriorgexact,−3,3),unknownexactingroupnhận0.

Alpha200/beta40×nreference/466640,probclip1e−6giữNB24. Centerkhôngởneighbors. Globalprior**loạig** đểkhôngđếmnhãnexactcủacùnggtrongcảpriorvàposterior. KhôngdùngL1residual/nhãnquery.

Trainingfeaturescrossfit5innerFULL/2SMOKE,cùngassignmentđộclậpnhãnseed2026/42vớiNB24. Queryouterheld/testmaptoànouterfit. Target-dependenttable,chọnmeans/std vàcoefsđều nằmouterfit. Khônggọilabeldevelopmentđãxemlàholdoutmới. IDkhônglàfeature;khôngLLM/externaldata/API.

Đối chứng chính: **NB24OOF/candidate0,95239** từngID/fold/seed,cached128coefs. SoNB19chỉthamchiếuthứhai. Gateđăngkýdelta**vsNB24**:pooled≥15ppm,macro≥10ppm,≥2folddương,worst≥−25ppm,LLdelta≤2e−6,APdelta≥−1e−4. Âmpooled/≥2foldâm/LLAPfailREJECT;positivekhôngđủgateINCONCLUSIVE. A/B/OOF10fold vẫnriêng,chưaOOFmatched.

Dữliệubácbỏ:OOFID/y/fold/NB24/candidate/corrections,metricseachfold,sourcehashes/encoderinnerassignment/feature_schema148,128cũnormidentical,parent24CSVhashfixed. Technicaltestinnerheldlabelinvariance,unknown/singlecontextneutral,querybatch/permutation,reference-labelsignal vàpreserved128baselinepredictions.

KaggleCPU+competition+OutputNB19/results_h19.zip **và** OutputNB24/results_h24.zip. Khôngtrainnền;chỉlabelcounttablesvà4smoother148. KhônghứaruntimeFULL;NB24scope81.207806slàbenchmarkkhác. FULLchỉKaggle.

Defaultsubmission.csv của25bâygiờchépnguyênbyte**NB24Public0,95239**; giữsubmission_nb24_public_095239.csv vàsubmission_original_experimental_095237.csvriêng. Candidate25xuấtriêng,khôngtựsubmit;submission_decision.jsonđềnghịgiữ24nếukhôngquagate.

LocalCPUonly:2048train34fraud/512test,2outer2innerfold,seed42,2threads,≤300s. Fixture19smoke đãcó;fixture24derivednguyênbyte từsmoke_results_h24.zip,vẫnproxyL1/sáubranches,crossfit/newcontext/optimizerphảichạythật. Khôngchọnwinnerbằngsmoke. Mộtnotebook25_ContextLocalTargetRisk,logicđộclậpnhúngsource.
