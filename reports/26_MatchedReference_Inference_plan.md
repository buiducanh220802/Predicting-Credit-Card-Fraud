# H26 — kiểm tra cỡ reference khi suy luận, không tăng số feature/model

NB25 được tính lại:vsNB24deltaOOF+8.463681ppm,macro+7.680354ppm;folds+4.344198/+22.815150/−4.118285ppm. CIconditionalfixedscores[−6.468165,+23.395526]ppm;pooled15/macro10khôngđạt,INCONCLUSIVE. LL/AP/Brierhơikém24. Userxácnhậncandidate25SHA331191c06f781f34a7e56eb648965bfeeb2779edd9a0a302cc384f3f3bf4819bPublic0,95239,cùngPublic24aa8… . Testpredictionskhácnhau(Spearman0.999984640,0dòngprobtrùng,top3000thay7ID),khôngđượcgáncùngPubliclàcùngvector.

Không có bằng chứng Bayes ceiling hoặc mọi phương pháp xử lý dữ liệu đều hết tín hiệu. Chỉ có dấu hiệu lợi ích giảm dần trong họ local-targetrisk+smoother hiện tại. Chẩn đoán đã lưu cho thấy4contextfeatures có SDquery/SDfit0.889224–0.927341,ởcảoutervàfullrefit. Source25trainencoderreferenceinner80%fit,querymaptoàn100%fit. Đây làhiện tượng đođược,chưa chứngminh gây giảmAUC.

**Giả thuyếtH26:** dùngcùngcỡreferencevớitraining, vàtíchphânbiếnthiênreference lúcquery, có thể cải thiện độ ổn định của blockcontext25. Khôngthêmfeature,tuneweight,refitmodel hoặcđổisốinnerfold.

**Đúng một thay đổi so NB25:** chỉthay20contextquerybasis từfull-reference100% sangtrungbìnhbasis củachính5innerreferencemaps(mỗimap80%fit) đãđịnhở25. CácmapdựnglạitừfitIDs/yvàinnerassignment đãlưu;khôngquerylabels. Global128queryfeatures,coefs149,normalization148,penalty,offset,weights,sáubranches vàmọitham sốgiữnguyên. Trainingkhôngchạylại.

Nếu Bfull là20rawhatbasis từmapfull,còn Bk từmapbỏinnerfoldk,cácscale vàcoeffscontext w được lấynguyênmodel25:

delta_correction = ((mean_k(Bk) − Bfull)/scale_context) @ float32(w_context).

candidate26_logit = stored25_logit + 0.24*delta_correction.

Mean-centeringcũtriệttiêu nênkhôngước lượngnormquery. KhiBk=Bfull thìdelta0chínhxác. Trungbìnhbasis/trungbìnhphầnbù ởmodeltuyếntínhlàtươngđương;khôngtrungbìnhrawcontrast trướcphi tuyến hat. Querybatch/permutationinvariant. AveragingkhôngbảođảmsaisốphânphốihayAUCtốthơn,phảikiểmOOF.

Trainingreference80%đãcócủaH25vẫngiữnguyên,khôngphảilặpthửL1inner3→5hoặcbaggingmodel/tree cũ. KhôngLLM/externaldata/IDfeature. IDchỉdùngghépvàxácnhậnfit/query. Mọi target statistic nằmouterfit;innerassignmentstoredseed2026FULL/42SMOKE.

Đối chứngchínhNB25exactOOF+test,deltagate15ppm pooled/10ppm macro/≥2positive/worst≥−25/LL≤2e−6/AP≥−1e−4vs25;thêmkhônggiảmAUCsoNB24. Nhãnđãxemdevelopment,nofreshholdout/Privateclaim. Nếukhôngqua,tạmdừngmởrộngcurrentlocalcontextfamily,giữNB24. Bướcđổihọmodel/featureinjectionlàgiảthuyếtkhác,chưađượctraintronglượtnày.

Dữliệubácbỏ:OOF25/26/24matchedIDs/y/folds,deltasbyfold,delta_contextcorrection,fitIDs/innerassignment/sourceparenthashes,meanbasisdriftdiagnostics. Technicalchecksidentical-referencezero,unknownneutral,querybatch/permutation,source/mode/IDs,modelcoefficientsfrozen,defaultNB24byteidentical.

KaggleCPU,competition+**chỉOutputNB25/results_h25.zip**,vì25đãcófitIDs/innerassignment/coefs/norm/OOF/test/CSVbest24. Khôngcần19/24input,trừsourceđãnhúng. Chỉdựnglạicounttablesvàchấmquery,khôngoptimizerfit. Defaultsubmission.csvgiữNB24Public0,95239nguyênbyte,candidate26riêng. FULLchỉKaggle.

LocalCPUonlysmoke_inputs,2048train34fraud/512test,2outer2inner,seed42,2threads,≤300s. Parent25fixturecopynguyênbyteoldsmoke_results_h25.zip,cachedL1/sáubranchesproxy;newencoding/averaging/deltachạythật. Khôngchọnwinnerbằngsmoke. Mộtnotebooknotebooks/26_Experimental_MatchedReference_Inference.ipynb.
