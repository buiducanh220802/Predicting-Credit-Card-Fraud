# H23 — thêm ngữ cảnh rủi ro cho AtomicSupport, đăng ký trước khi chạy

Kết quả NB21 đã được tính lại: OOF0.950858090624, thấp hơn control1600.950874787600 là16.696975ppm; ba fold đều thấp hơn control. Dừng global/conditionalrank20 trong cấu hình đã thử, không nộp hai candidates này. Giữ CSV Experimental gốc0,95237.

Giả thuyết H23: cùng một điểm exact ở amount/hours/distance/balance có thể có độ bất thường khác nhau giữa bốn nhóm CVV/riskflags. AtomicV2 hiện đã có normalized marginal support và context theo merchant/txn_count/foreign/card_type, nhưng chưa có contrast exact-versus-neighbors theo nhóm tổng hợpCVV/riskflags trong smoother. Một block feature thuần predictor này có thể biểu diễn tín hiệu còn thiếu mà không train lại nền.

**Đúng một thay đổi:** append bốn risk-conditional atomic contrasts, mỗi contrast qua5basis tuyến tính từng đoạn có cùng knots arcsinh[-2,-1,0,1,2], tổng20cột vào SmoothDesign108cột của penalty160. Fit lại duy nhất smoother mở rộng128cột. Giữ marginL1,cả sáu branches,weights,các cột cũ,penalty160,optimizer nguyên bản và correction weight0.24. Không sửa cutoff/weights,không train riêng nhóm0,không gating theo nhãn.

Nhóm predictor cố địnhg=2*(cvv_retry_count>0)+any(six riskflags). Bốn trường/radiuscent lấy từ AtomicV2: amount25,hours10,distance10,balance100. Đếm exact/neighbors trong fit,leave-one-out cho fitrows. Shrinkgroup_prior=40*n/466640 và local group prior giống AtomicV2; không dùng target hoặc query để dựng bảng. Query thiếu nhóm tham chiếu nhận contrast0. Means/std của basis mới chỉ fit trên fitrows,std floor.04. Toàn bộ features phải độc lập nhãn/querybatch,không dùngid.

Đối chứng: cache NB19control160 cùng source/folds/IDs; candidate=commonbranches+.24*smoother128. OOFOuter3seed2027 từ chínhscopeNB19; fullrefit699960/test299984 tách riêng. Không phải OOF củaA/BhoặcCSVExperimental gốc. Yêu cầu source/runtime/weights/seeds/IDs/y và cột/normalization olddesign khớp cache. Không tự fit nền nếu thiếu input.

Metric/gate trước chạy: pooleddelta≥15ppm,macro≥10ppm,≥2/3fold dương,worst≥−25ppm,deltaLL≤2e−6,deltaAP≥−1e−4. Candidateâm hoặc≥2foldâm hoặcLL/APfail thìREJECT; positivekhôngđủgateINCONCLUSIVE. Nhãn đã xem qua nhiều lượt, chỉdevelopment,không gọi independent confirmation. Không chọn winner bằng SMOKE,không dùng Public đểquét feature/penalty.

Dữ liệu bác bỏ: OOF ID/y/fold/control/candidate/riskgroup/corrections của mọi dòng,foldmetrics; cache/modelcoeffs/feature_schema/sourcehashes; testsubmission đúng sample. Chỉ xuất candidate khiOOF/testđầyđủ. submission.csv nguyênbyteExperimental gốc.

Kaggleinput: competition+OutputNB19hoặcresults_h19.zip; CPU,numpy/pandas/scipy,không GPU/LLM/estimators nặng. Chỉ fit bốn smoother nhỏ (3outer+fullrefit),không chạyL1/GBDT/EBM/RealMLP. Không hứa runtime cụ thể trước FULL.

Local: fixture smoke_inputs/h23_nb19_matched_smoke.zip được copy/filter từh19_completed_cache_for_rank20_smoke.zip,chỉ lấy ba scopesđúngsource,2048train thật/512test thật,2fold,seed42,CPU2threads,timeout300s. L1/sáubranches trong fixture làproxy cũ; AtomicV2/riskfeatures/optimizer mới phải chạy thật. Không dùngproxyOOF để chọn mô hình. Notebook duy nhất dự kiến notebooks/23_Experimental_RiskConditional_Atomic.ipynb,runner notebooks/run_smoke.py.

Đã đọc: NB19runtime,representation/numerical_signals/smooth_offsets,atomic_extensions,PRIOR_EXPERIMENTS,NEW_RANKING_SIGNAL_EXPERIMENTS,NB17CQ12vàlog20/21. H23 không lặp CQ12 conditionalCDF,annularwavelet,atomiccoherence,two-dimensionalinteractiongrid hoặc score rankblend. Context-group encoding mới vẫn là giả thuyết,không cam kết tăngPublic.
