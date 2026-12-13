# Notebook30 — thử cả5 hướng trên Ultimate

Notebook bàn giao duy nhất: [30_Ultimate_Five_Ablations.ipynb](../notebooks/30_Ultimate_Five_Ablations.ipynb).

Đã chạy SMOKE CPU bằng thuật toán thật cho cả5 hướng. Chưa chạy FULL/GPU/Kaggle và chưa có private score mới. Các điểm trên mẫu nhỏ chỉ kiểm tra kỹ thuật, không chọn mô hình thắng.

## H30 — hierarchy/Markov

Thay lookup cha dùng chung bằng cumulative path fit-only và backoff theo từng dòng query. Giữ số cột, smoothing8/finalamount12 và Markov20/15. Bản control giữ nguyên hành vi legacy. Test literal unknown-parent và đổi thứ tự/batch PASS.

## H31 — atomic-window cross-fitting

Chỉ dựng lại supervised atomic-window columns cho inner GLM bằng cùng deeper_splits đã dùng cho TE. Outer GLM và features cấp booster giữ nguyên; chỉ hai residual pillars thay đổi. Test đổi nhãn inner-held không ảnh hưởng inner-training block sau sửa PASS. Hai cột dense/standalone của prediction bank giống control nguyên số.

## H32 — constrained meta

Giữ Platt calibration,objective,L2=20,bounds và4pillar, chỉ thêm sum(beta)<=w0. SLSQP có kiểm optimizer success/feasibility. Unconstrained path khớp số với meta-function nguồn trong test; không tự chọn weight từ Public/Private.

## H33 — native categorical CatBoost

Chỉ nhánh residualCB dùng raw string CATS và cat_features trong cả train/predict Pool. Margin baseline chỉ tính một lần. Test CatBoost CPU thực và kiểm unchanged3pillar PASS.

## H34 — conditional quantile surprise

Giữ5Ridge residual nguồn, thêm15cột từ Q05/Q50/Q95 của5biến hành vi. Fraud label không được dùng. Features train nhận2fold behavioral cross-fit; query dùng toàn bộ fit partition. Mỗi design train45 quantile regressors, tạo15features; sửa crossing bằng sort, spread floor từ fit IQR và clip[-20,20]. Không quét hyperparameters.

## Gắn input và chạy FULL trên Kaggle

1. Import notebook30, chọn GPU P100 hoặcT4 (chỉ dùngcuda:0). CPU fallback có sẵn nhưng FULL chưa đo thời gian.
2. Gắn3CSV chính thức: train.csv,test.csv,sample_submission.csv của playground-series-s6e11.
3. Gắn submission.csv gốc của Ultimate từ Drive. SHA256 phải là ab2e05509bcc4436c94e7dbc764525a64d302bf7be12eb0cea41c70f7e12d211. Có thể đổi tên file thành ultimate_submission.csv, giữ nguyên bytes. Không cần gắn notebook nguồn, code phụ hay OOF bank.
4. Giữ MODE=AUTO, Run All. FULL chỉ bật trên Kaggle; bật FULL local bị từ chối trước train.
5. Kết quả nằm trong /kaggle/working/h30_results/. Mang về results_h30.zip để phân tích tiếp.

FULL dùng5outerSKF42 và kiểm đúng canonical id,fold SHA6d734216…;5meta folds trong mỗi outer-fit,5TE-inner/4inner-inner,2encoder/model seeds42/137. Meta không train từ globalOOF của outer-held. Inner-meta models dự đoán thêm outer-held để đánh giá70/30 có đúng tỷ lệ80%train của fold-average. Budgets .8inner-meta/1outer/1.25production. Bốn pillar khóa sẵn, không LOPO lại.

Thí nghiệm này tốn nhiều train hơn bản gốc:62scope-seed khi không có cache. Thời gian FULL chưa đo; không suy từ SMOKE hoặc hứa chạy xong trong một phiên. ZIP checkpoint được cập nhật sau mỗi scope-seed. Nếu ngắt, gắn results_h30.zip của lần trước làm input rồi chạy lại cùng notebook; cache chỉ được dùng khi code thực thi/config/package/backend/fitID+y+X/queryID+X khớp. Phần đang làm dở có thể train lại. S6E11_MAX_NEW_SCOPE_SEEDS có thể đặt qua os.environ ở cell cấu hình để chia lượt;0 mặc định chạy hết, PARTIAL chưa có kết luận đầy đủ.

## File nào để dùng

Mặc định submission.csv vẫn là bản Ultimate gốc nguyên byte. Sáu file huấn luyện lại/tạo mới nằm riêng:

- submission_control_retrained.csv
- submission_h30_hierarchy.csv
- submission_h31_atomic_inner.csv
- submission_h32_constrained_meta.csv
- submission_h33_native_cat.csv
- submission_h34_quantile_surprise.csv

Các file để đem về: outer_oof.csv,comparison.csv,fold_metrics.csv,meta_weights.json,production_meta_weights.json,production_base_oof.npz,test_predictions.npz,run_summary.json,split assignments vàcache; tất cả trong results_h30.zip. Không có thao tác submit tự động.

A và B lịch sử giữ riêng, chưa có matchedOOF trong phép thử này. OOF0.951172 nguồn không phải paired control score mới. DefaultCSV gốc C giữ Private0.94861 do user cung cấp; private của mọi candidate mới chưa biết. Gate development không là bảo đảm Private; nhãn đã được dùng trong nghiên cứu trước.

## Kiểm tra local đã thực hiện

Fresh process qua notebooks/run_smoke.py,2048train/512test,CPUthreads2,seed42,2fold ở mọi tầng,4boostingrounds/quantile3 và CPU GLMmax16. Cả5hướng không dùng proxy. Fit counts:77denseGLM,35CatBoost,49LightGBMclassification,315quantile;5GLM chạm iteration budget SMOKE, không tuyên bố hội tụ FULL.

10behavior tests PASS: hierarchy/backoff,batch invariance,atomiclabelisolation,meta constraint+source parity,CatBoost categories+baseline,quantiletargetexclusion,canonicalfold rejection,livecode fingerprint,cache wrongy/queryorder rejection,CSVduplicate/nonfinite rejection. Selected4source outputs khớp trên boundedCPU fixture; test bỏ fit XGB không được giữ vì XGB/pandas local không tương thích. Không ảnh hưởng notebook30 vì notebook30 không dùng XGB. GPU parity chưa chạy.

Đọc lại7submissionCSV512rows/uniqueID/sampleorder/schema/finite/range PASS; outerOOF2048rows và AUC tái tính khớp.35cache của engine hiện tại có fit/query IDs disjoint; atomic/native unchangedpillars khớp nguyên số; ZIPCRC và originalsourceSHA PASS. Hai reviewer độc lập rà source/protocol; guard canonicalfold thiếu đã bổ sung và có negative test. Notebook lưu output SMOKE thật, không tạo output FULL giả; chưa kiểm bằng notebook viewer trực quan.

Bằng chứng: [smoke_verification.json](../outputs/30_ultimate_five/smoke_verification.json), [unit_final.log](../outputs/30_ultimate_five/unit_final.log), [smoke_final.log](../outputs/30_ultimate_five/smoke_final.log). Source generator chỉ phục vụ kiểm tra local; mọi logic Kaggle đã được nhúng trong notebook.
