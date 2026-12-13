# NB28 — curvature LocalRisk handoff, 01/12/2026

Notebook duy nhất: notebooks/28_Experimental_Curvature_LocalTargetRisk.ipynb. SHA256 3c668cc43f1d33bec4a4668e88f8aa81538487932d15172e2d7f351eed5f3a17.
Hypothesis/gate registered trước fit tại reports/experiment_log.md và outputs/28_curvature_local_risk/registered_hypothesis.md.

Một thay đổi vs NB24: thêm penalty second-difference trên20hệ số LocalRisk, Q=S D.T D S chuẩn trace20, strength1, lambda160*nfit/466640. Giữ L2gốc160,128basis/norm/priors/radii/innercrossfit/L1offset/6branches/weights/.24. Không constraint đơn điệu; joint refit có thể đổi cả old108coefs. Không H25/H26/NB27 hoặc sweep. Default submission.csv giữ NB24 Public0.95239 nguyên byte; NB27 Public cũng0.95239 nhưng chưa qua gate, không làm anchor.

Fresh-process smoke PASS exit0, 1.572s,2048train/34fraud/512test,CPU/threads2/seed42/2outer2inner; optimizer maximum60iterations, thực tế [55, 55, 52]. Lệnh: bundled python -X utf8 notebooks/run_smoke.py notebooks/28_Experimental_Curvature_LocalTargetRisk.ipynb --timeout300. Không FULL/ref/model nền train local.

REAL: AtomicV2, LocalRisk24 crossfit, reconstruct128columns, stored normalization/parent-correction checks, Q, optimizer SciPy ridge+curvature, xuất OOF/test/CSV. PROXY: cachedL1/six-branch scores và parent24smoother đã fit trên margins proxy của fixture cũ. Tiny synthetic arrays chỉ dùng technical gradient/nullspace tests, không thay dữ liệu smoke_inputs. Không chọn winner từ smoke.

PASS: full objective float64 finite-difference gradient maxerror 1.76e-09; inheritedfloat32 directional error 4.13e-05; Q symmetricPSD/rank12/trace20; affine rawcurves nullspace; extra gradient trên intercept+old108 bằng0; strength0 optimizer khớp NB24 từng hệ số và số iterations; encoder held-label isolation/batch/permutation/unknown. Reconstructed columns/all128normalizations/inner assignment,parentcoefs preserved; parentquerycorrection khớp dung sai2e−6/2e−5; candidate formula exactly. CSV readback4files schema id,is_fraud/512IDs đầyđủ unique/sample order/non-null/finite[0,1],OOF2048ID/y/folds/coverage;defaultbytecopy;ZIPCRC; noLLMimports.

Negative tests PASS before fit/CSV: wrong source, labels, test IDs, wrong archive, missing outer parent model. FULL outsideKaggle blocked; optimizer failure stops. Real ZIP19/24 manifests readiness read-only PASS; không chạy featureFULL/optimizerFULL. Không reviewer độc lập mới.

NOT_RUN: Kaggle FULL3outer/inner5seed2026 + full_refit, new128-column fit on699960train, Public/Private28. GPU not needed. Không hứa cải thiện Private; labels development đã dùng nhiều lần. Gate unchanged vsNB24: pooled>=15ppm,macro>=10ppm,>=2foldpositive,worst>=−25ppm,LLdelta<=2e−6,APdelta>=−1e−4. A/B lịch sử và baseline10fold tách riêng.

Kaggle: import notebook; attach competition playground-series-s6e11 + **exact results_h19.zip + results_h24.zip**. CPU/AcceleratorNone,InternetOff,MODEAUTO. Chỉ numpy<2.4,pandas,scipy; không cần XGB/LGB/EBM/MLP package. Mọi source nhúng; input chỉ dữ liệu/cache, không thực thi source input. Notebook check SHA ZIP/source/NB24file; nhiều ZIP cùng tên thì chỉ rõ CACHE19_INPUT/PARENT24_INPUT. Thiếu cache thì dừng, không fallback train nền6giờ.

Candidate: **submission_h28_curvature_local_risk.csv**. Default **submission.csv** = NB24 SHAaa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709 nguyên byte. Original Experimental0.95237 giữ riêng. Bring back **/kaggle/working/h28_curvature_local_risk/results_h28.zip** trước khi quyết định submit; gồm OOF/foldmetrics/NPZcoefs+Q+norm+innerIDs/curveheights/runtime/manifest/environment/CSV. Gate unmet => KEEP_NB24_DO_NOT_SUBMIT_CANDIDATE. User tự FULL/review/submit, không KaggleAPI/CLI/browser/push/token.

Evidence: outputs/28_curvature_local_risk/{build_manifest.json,smoke_verification.json,smoke_stdout.txt,smoke_stderr.txt,smoke_model_checks.csv}; outputs/smoke/28_Curvature_Local_Risk/smoke_results_h28.zip. Source/runtime unchanged NB24 embedded, new curvature_offsets.py and runtime28.py isolated.
