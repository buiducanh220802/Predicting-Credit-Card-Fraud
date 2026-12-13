# H24 — cross-fitted local target-risk contrast, đăng ký trước khi train

NB23 được tính lại: control0.950874787600,candidate0.950875601501,delta+0.813901ppm;folds+6.068228/−1.141149/−3.442716ppm,REJECT. LL tăng,AP giảm. Dừng H23,không giữ block riskconditionalatom trong thí nghiệm mới. Người dùng đã xác nhận Public0,95236 thuộcsubmission_h23_risk_atomic.csv; submission.csv trongZIP vẫn nguyênbyteExperimentalgốc. Publiccontroltrainlạichưacó,khôngquytoànbộdeltaLBvớigốcchoriêngblockfeature.

**Giả thuyếtH24:** độ nổi của điểm exact không tự cho biết rủi ro fraud. Một feature đo odds fraud ở điểm exact so với vùng lân cận, có co rút và cross-fit nhãn, có thể cho smoother tín hiệu trực tiếp hơn. D03đãcóexactTEvớipriortoàncục; H24thêm sự chênh giữa exact và *local-neighborhood target prior*, không phải frequency-only,riskgroup/CQ12CDF hoặc lưới tương tác2D.

**Đúng một thay đổi so với control160NB19:** append bốn localtargetriskcontrasts×5basis=20cột vào108cộtsmoothergốc. Giữsáubranches,L1margin,weights,optimizer,penalty160 vàcorrectionweight0.24. H24khôngkếcand23; không thay đổi mô hình nền/nhánh/seed,khôngsweep.

Bốntrường vàradiuscentgiữAtomicV2:amount25,hours10,distance10,balance100. Với reference chỉ trongfit:

- p0=(fraud_ref+0.5)/(n_ref+1).
- p_near=(fraud_neighbors+alpha*p0)/(count_neighbors+alpha),alpha=200*n_ref/466640.
- p_exact=(fraud_exact+beta*p_near)/(count_exact+beta),beta=40*n_ref/466640.
- contrast=clip(logit(p_exact)-logit(p_near),−3,+3). Clipprobability[1e−6,1−1e−6]. Queryexactchưathấynhận0. Center không tính trongneighbors.

Alpha=5×beta cố định trước kết quả để localprior được co mạnh hơn exactposterior; beta40 và exposure466640 lấy cùng quy mô countprior AtomicV2. Không chọn hyperparam bằng validation/Public.

Trainingfeatures phải cross-fit5innerfold trênFULL,2trênSMOKE. Assignment dùng permutationrowindex,seed2026FULL/42SMOKE,**không dùngy đểchiafold**. Featurecho mộtinnerheldfold chỉ dùngX/y của các innerfitfold. Không dùngcachedL1residuals đểtạobảng vì margins của refrows có thể phụ thuộcnhãn innerheld gián tiếp. Chỉ lấyL1margins làmoffset cho smoother cuối nhưcontrol. Queryouterheld/test dùngmaptừtoàn bộouterfit,khônglabelquery.

Basis là5fixedhat của arcsinhcontrast,knots[-2,-1,0,1,2];me/std chỉ từcross-fittedtrainingfeatures,floor.04. IDkhônglàfeature. Không routing/trainriêngnhóm,khôngLLM/nhãnLLM/nguồndữliệumới.

Đối chứng NB19control160matchedOuter3seed2027,fullrefittáchriêng. Gategiữ15ppm pooled,10ppm macro,≥2folddương,worst≥−25ppm,LLdelta≤2e−6,APdelta≥−1e−4. Âmpooled/≥2foldâm/LLAPfailREJECT;positivekhôngđủgateINCONCLUSIVE. Reuseddevelopmentlabels,khôngindependentholdout/Privateclaim. A/BvàCSVExperimentalgốcvẫnriêng,chưaOOFmatched.

Dữliệubácbỏ: OOFID/y/fold/control/candidate/corrections,foldmetrics,encoderinnerassignment/fitIDs,coefs/featureschemas,sourcehashes,testsubmissionsamplealignment. Testkỹthuật: đổi nhãn cảinnerheldfold khôngđổifeaturecủafoldđó;labelrefthayđổiphảicóảnhhưởng;unseen/range/batch/permutation,wrongcacheguard. CandidatechỉxuấtkhiOOF/testđủ; thêm submission_decision.json ghi rõ cóquagatekhông,khôngtựsubmit.

KaggleCPU,numpy/pandas/scipy,competition+OutputNB19hoặcresults_h19.zip. Chỉ4smoother nhỏ,thêmfitprefixcounttables;khôngL1/GBDT/EBM/RealMLP/GPU. Chưa biết runtimeFULL24; NB23đãghi96.20scho4scopes là một benchmark khác,khôngcamkết24cùngthờigian.

Localonlysmoke_inputs/CPU/seed42/2048train34fraud/512test/2fold/300s,dùngfixtureh23_nb19_matched_smoke.zip nguyênbyte. Nhánh targetencoding/basis/smoother phảichạythật,L1/sáubrancheslàproxycũ;khôngchọnwinnerbằngsmoke. Mộtnotebooknotebooks/24_Experimental_LocalTargetRisk.ipynb,builder/runtime trongoutputs/24_local_risk/.
