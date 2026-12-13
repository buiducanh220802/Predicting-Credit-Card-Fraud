# Notebook30: timeout và dùng lại kết quả

## Thời gian từ log người dùng

Ảnh xác nhận FULL699960train/299984test,seeds42/137; outer1/5 xong tại17635.2s, mất17607.7s; outer2/5 xong tại35542.6s, mất17907.4s. Phiên bị timeout43212.3s. Đây là thông báo max execution duration trong ảnh, không dùng riêng exit137 để kết luận lỗi bộ nhớ.

| Phần | Thời gian quan sát |
|---|---:|
| Outer1 | 4h53m27.7s |
| Outer2 | 4h58m27.4s |
| Trung bình2outer | 4.93265h |
| Sau dòng hoàn thành outer2 đến timeout | 2h07m49.7s |

Nếu tốc độ giữ nguyên,5outer riêng lẻ ước24.6633h, chưa tính production refit. Đây là ngoại suy từ2fold, không phải thời gian FULL/recovery đã đo. Dung lượng Output3.94GB không cho biết tỷ lệ hoàn thành.

Nguyên nhân thiết kế: driver.py248–266 chạy5outer×(5meta+1outerfit)×2seeds, rồi2productionrefits, tổng62scope/seed. Mỗi scope mới có23denseGLM+5CB+7classifierLGB+45quantileLGB, tổng4960fit thuộc các bộ đếm chính, còn có930Ridge/144Platt/36metaoptimizations. Nguồn: outputs/30_ultimate_five/{driver.py,design_generated.py,changes.py,models.py}. CatBoost dùng devices0, GLM dùng CUDA mặc định/FP64, LightGBM không bậtGPU; GPU thứ2 không được lập lịch. Defaultlimit0 chạy toàn bộ là lựa chọn quá nặng cho phiên12h; smokeCPU18s trước đó không đo chi phíFULL.

## Những gì dùng lại được

- cache/*.npz chứa prediction banks theo scope/seed/arm, orderedIDs,fitlabels,split assignments và metadata. Đây là phần giữ lại train đã hoàn tất. Không chứa toàn bộ fitted model/feature state nên một phần trong design đang dở có thể cần tính lại.
- results_h30.zip là snapshot các file đã đóng gói ở checkpoint. Driver.py179–201 ghi cache từng arm trước, nhưng chỉ cập nhậtZIP sau khi cả5base arms của scope/seed đã xong. Vì vậy loosecache có thể mới hơnZIP; cần giữ TOÀN BỘ h30_results.
- checkpoint_manifest.json dùng kiểm engine/environment/lastscope vàfitcounts (fitcounts theo process, không tự là phần trăm tiến độ).
- fold_assignments.csv,meta_weights.json,outer0/1_meta_folds.csv vàouter0/1_meta_training.npz dùng kiểm/tái tạo các bước đã chạy. meta_training không phải finalouterOOF; không lấy điểm nội bộ đó làm bằng chứng Private.

Ảnh xác nhận2outer hoàn tất; chưa đọc bytes thực của bất kỳ checkpointKaggle nào. Chưa thể xác nhận cache nguyên vẹn/khớp môi trường hoặc tính điểm2outer từ ảnh. Có thể tái tạo heldout predictions từscope banks+metaweights mà không train khi user cung cấp artifact thật; chưa làm phép tái tạo đó.

## Notebook chạy tiếp

File mới duy nhất bàn giao: notebooks/30_Ultimate_Five_Ablations_Resume.ipynb. Giữ nguyên cả7Pythoncells gốc,ENGINEd5c90b1a… vàmã mô hình. Chỉ thêm top-level recoveryguard, không định nghĩa thêmfunction/class/lambda làm đổi runtimecache signature.

Guard nhập loosecache trước, rồiZIP; kiểm filename=SHAmetadata,source,ENGINE,runtime,packages/Python/GPU/threads và từ chối nội dung xung đột cùngkey. Không có cache tương thích thì dừng trước train. GiữT4 và môi trường cũ; đổiP100 hoặcpackage sẽ không khớp cache đã tính. Original driver tiếp tục kiểm IDs/y/X của từng fit/query khi dùngcache.

Mặc định8scope/seed MỚI mỗi lượt. Theo tốc độ2outer đã quan sát,8assessmentgroups ước3.2884h cộngrestore/ZIPI/O; đây không là bảo đảm12h, production refit có thể lâu hơn. PARTIAL là dừng chủ động saucheckpoint, không là kết quả cuối. Inputthứ3 là Outputcũ gồmcache và/hoặcZIP tênresults_h30.zip. Giữ haiinput cũ competition+originalUltimateCSV.

Trước khi chạy thêm, ưu tiên cung cấp toàn bộh30_results quaDrive để kiểm cache và điểm2outer; tối thiểu checkpoint_manifest.json+meta_weights.json+timelog giúp xác định tiến độ/môi trường. Không chạy lại bản30cũ từđầu. Không tự promote candidate hoặc coi2fold đã đủ xác nhận thắngPrivate.

## Kiểm thử recovery

CPUfreshprocess qua notebooks/run_smoke.py notebooks/30_Ultimate_Five_Ablations_Resume.ipynb --timeout300 EXIT0,45.041s,2048train512test,seed42,2fold,threads2,boosting4/quantile3/GLMmax16. Cả5armsREAL;7submissionCSV bytehash trùng bản cũ nguyên số; originalchampionslice không đổi.8Pythoncells chạy;source7cells gốc byte-identical.

7syntheticcachetests PASS: loose mới hơnZIP được giữ; duplicateidentical được chấp nhận/conflictingbytes bị chặn; sai metadatafilename/environment/missingcheckpoint bị chặn; corecells/actualruntime signature giữ nguyên cảSMOKEbranch vàFULLguardbranch mô phỏng. LegacyZIP-only test RED trước, recoveryguardGREEN. CácfixtureSYNTHETIC chỉ kiểm kỹ thuật import, không là Kaggle predictions. FULLguardbranch mô phỏng không fitestimator.

Peerreview độc lập không thấy lỗi material ởguard. Bằng chứng outputs/30_resume/{verification.json,recovery_tests.log,red_legacy.log,smoke_resume.log}. Chưa chạyFULLrecovery/GPU trêncheckpoint thật; chưa cóPrivate mới. Không dùngKaggleAPI/CLI/browser.
