# H30 checkpoint JSON review — 2026-12-05

## Tiến độ đã xác nhận

Hai JSON gốc được sao chép nguyên byte vào outputs/31_partial_oof/user_json/. Manifest engine là d5c90b1a505fa0cff5af952c1808e363196556198d204404613c54ee7445528a, đúng notebook30/Resume. cache_hits0 và restored_files0;145cache_writes=29nhóm×5basearms. Các bộ đếm khớp cùng29nhóm:667GLM=29×23,145CB=29×5,203classifierLGB=29×7,1305quantile=29×45, tổng2320trackedfits.

Checkpoint cuối: outer2_meta2,seed44. Nhóm tiếp theo theo lịch là outer2_meta2,seed139, trừ khi loosecache mới hơn đã ghi thêm. Hai outer0/1 đủ24nhóm;5nhóm đã hoàn tất trong outer2. Có62nhóm toàn lịch,33nhóm chưa ghi trong snapshot này. Đây là số nhóm, không là phần trăm thời gian hoàn thành.

Môi trường gốc: TeslaT4,Python3.13.16,torch2.11.0+cu130,threads4,numpy2.1.3,pandas2.3.3,scipy1.16.3,sklearn1.6.1,LGB4.6.0,CatBoost1.2.10. Resume training cần giữ môi trường phù hợp; read-only audit có thể chạy CPU.

## Trọng số đã kiểm

meta_weights có đúng12entries=2outer×6arms; tất cả optimizer_success=true, parameters/effectiveweights hữu hạn và khớp công thức. H32 có effectiveanchor0 ở cả2fold, đúng ràng buộc. Calibration của H31 giữ nguyên dense/standalone, H33 giữ nguyên3pillar không đổi, H32 giữ calibration control. Anchor âm của control hợp lệ theo mô hình residual cũ, không tự là bug.

Objective của H34 thấp hơn control trên hai meta-training banks; đây là mục tiêu fit trong outer-training, không là heldoutAUC hay bằng chứng Private. Không dùng các objective này chọn hướng thắng.

Chưa nhận prediction arrays của Kaggle, nên chưa tính được AUC thật hoặc xác nhận mọi NPZ nguyên vẹn. Phân tích chi tiết máy đọc được: outputs/31_partial_oof/received_json_analysis.json.

## Lấy kết quả nhỏ mà không train thêm

Notebook duy nhất bàn giao lượt này: notebooks/31_H30_Partial_OOF_Audit_NoTrain.ipynb. Chọn AcceleratorNone, gắn Output cũ (h30_results hoặc results_h30.zip) làm input rồi RunAll. Nó không đọc train/test chính thức và không cần originalsubmission, không train/fit lại bất cứ estimator/calibration/meta nào.

Cho2outer hoàn chỉnh, notebook tự chọn120cacheentries:100meta+20outerrefit. Với mỗi outer: lấyq1 từ5meta×2seeds; lấyq0 từ2outerrefit; trung bìnhlogits đúng thứ tự, ghép70/30, rồi dùngsavedPlatt vàsavedmeta parameters. H32 dùngrawbankcontrol. Có279984hàng partialOOF,6logitvectors.

Kiểm engineknown/source/environment giữa cache vàmanifest cũ; canonical id,foldSHA; fit/queryID+y+order/hash; pairingrawXhashes giữa cácarms/seeds cùngscope; seed/scale; runtimeidentity nhất quán. Tái tạo innerOOF đối chiếu outer0/1_meta_training.npz và tái tính regularizedobjective của savedweights. Hash nội dungX được so giữa cácbank, chưa tái tính trên rawtrainX vì không đọc rawfeatures.

Output /kaggle/working/h30_partial_audit/h30_partial_audit.zip chứa partial_outer_oof.npz,partial_fold_metrics.csv,partial_comparison.csv,partial_summary.json,cache_index.csv và2JSON. Cácmảngthô16,239,072bytes≈16.24MB trước nén, không gồmcache/models; gói thực cómetadata vàcompressionoverhead, dung lượngFULL chưa đo. Chỉ cần gửi gói này, không chuyển3.94GB.

Chỉ báo điểm2fold; full5fold vàPrivate vẫn chưa biết. Promotion luônfalse. Nếu một fold đã vi phạm worst-fold gate−50ppm đăng ký trước, ghi rõ vi phạm criterion đó; không suy ra Private sẽ kém. Không tự tạo submission.

## Kiểm thử local

Freshprocess notebooks/run_smoke.py notebooks/31_H30_Partial_OOF_Audit_NoTrain.ipynb --timeout300 EXIT0,1.450s. Chỉ đọc existingREALCPU cachefixture tại smoke_inputs/h30_partial_audit (2048IDs,2outer/2meta,seed42), không fitmodel, khôngpredictionproxy.30requiredcacheentries tái tạo cả6OOFvectors khớp sourceCPUOOF atol2e−12; input/OOF/checkpoint fixture là realCPUoutputs cũ, không phải dữ liệuFULLKaggle.

9testsPASS gồm literalmetamath/ROC/AP/ties,APrawlogits dưới sigmoid saturation,sourceengine pin,pairedinputXhash rejection,wronglabels/queryorder rejection,weights consistency,rawcache regression và ZIP-only regression/CRC. Reviewer tìm3điểm APsaturation/provenance/pairing; đã kiểm nguồn driver.py204–207, viết REDtests và sửa trước freshSMOKE. AST không có estimatorfit/train API calls. Mọilogic nằm trongnotebook, depsnumpy/pandas/stdlib. Chưa chạy notebook31 trêncacheFULLthật; chưa cóAUCPrivate mới.

Logs: outputs/31_partial_oof/{unit_tests.log,smoke_audit.log,review_red.log}. NoKaggleAPI/CLI/browser/token/submit. A/B/C vàsource mô hình giữ nguyên.


## Source-selection repair

The updated notebook has H30_SOURCE_PATH in its last cell. Leave it empty for one attached output. With multiple H30 sources, copy exactly one path from the error list into that setting and rerun the cell. A selected loose root only uses its own adjacent results_h30.zip. Source-selection regression and existing reconstruction tests: 18/18 PASS; fresh no-fit SMOKE 2.037s. Actual attached Kaggle paths and predictions remain uninspected.
