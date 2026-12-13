# NB44 — tiếp tục fold cuối sau timeout phiên 12 giờ

## Đã xác nhận

Ảnh người dùng gửi ghi `cancelled after 43212.7s (timeout exceeded)`,
`exceeded the max allowed execution duration`, exit137. Đây là trần thời
gian khoảng12h của phiên đã chạy, dù user báo quỹ GPU vẫn còn.

Bản trước đặt cap phiên25h quá cao so với giới hạn vừa quan sát. Đã sửa
**SESSION_LIMIT_HOURS=12**, giữ TOTAL_GPU_BUDGET_HOURS=25 và reserve900s.
Notebook sẽ ngừng fit khoảng11h45 để còn15phút đóng gói. Không thể kéo
dài phiên đã bị nền tảng hủy; chạy tiếp bằng phiên mới từ checkpoint.

## Checkpoint mới nhất: chỉ còn outer fold4

Đã tìm và audit `outputs_kaggle/results_nb44_autorun.zip`,64.928.457bytes,
SHA256 `6f25990981cd80e145cf097a33bbb5be20a3b9b1af0bd15d8d699bf95672fae6`.

- **Folds0,1,2,3 đã hoàn tất**, có đủ8committed queries C68/M.
- Paired coverage **559968/699960=80%**;139992dòng của fold4 còn NaN.
- Fold4 C68 đã commit3bundle CV, unit4 trong log chưa có payload.
  Đủ16predictionarrays mỗi bundle, đúngschema/dtype/shape/finite/hash.
- Fold4 M chưa bắt đầu. Còn60mainunits =9C68+51M, kèmhelpers theo recipe.
- Ledger đã charge43346.9933s≈12.0408h, còn≈12.9592h trong allowance25h.
  Ledger có reserve300s ở snapshotRUNNING để tính bảo thủ khi bị tắt cứng;
  đây là bộ đếm notebook, không đọc số dư quota của tài khoản qua API.

Thời gian hoàn tất fold2≈18130s vàfold3≈18045s, gần5h/fold. Fold4 đã làm
được một phần C68, nên ước khoảng **4–5h nữa** để lên kế hoạch; không bảo
đảm thời gian thực tế. Khi đủ5fold/699960coveredIDs mới FULL_OUTER_COMPLETE.

## Chạy nốt

1. Import [notebook đã cập nhật cap12h](../notebooks/44_NB37_Auto_All_Folds_25h.ipynb).
2. Gắn competition `playground-series-s6e11` và [ZIP mới nhất đã audit](../outputs/44_fixed_champion_validation/received_20261213_autorun_timeout/results_nb44_autorun.zip).
   ZIP64.9MB này đã có baCSVthamchiếu, không cầnNB37Output riêng.
3. GPU TeslaT4, InternetON nếu thiếupackages, môi trường khớp checkpoint.
   GiữMODE=AUTO, pathtrống nếu chỉ có mộtcheckpoint; **Run All**.

Không cần chỉnhFOLD_TO_RUN: scheduler tự chọnfold4, giữ nguyên bốnfold trước
và3bundle C68 đã commit. Dùng đúngoutput mới vừa chạy12h, không bắt đầu
lại từ gói starter cũ. Allowance đã dùng theoledger được giữ, khôngreset.

File cần lấy sau phiên:
`/kaggle/working/nb44_autorun/results_nb44_autorun.zip`.
Báo cáo chuẩn: `/kaggle/working/nb44_fixed_validation/validation_summary.json`,
`outer_oof.csv`, `fold_metrics.csv`, `validation_report.txt`.

## Kết quả tạm trên bốnfold, chưa phải FULL5

| Recipe | Pooled ROC-AUC,559968coveredrows |
|---|---:|
| C68 | 0,952491705950 |
| M | 0,952679216502 |
| 75/25 | 0,952678989848 |
| 50/50 | 0,952770007215 |

Primary mean-fold delta50−C68=+0,000263044589; thắng4/4fold đã có, worst
delta=+0,000181226376. Pooleddelta=+0,000278301265 với conditional95%CI
[+0,000156486944;+0,000400115587]. Đây chưa phải CI cho mean-fold/training/
selection uncertainty. SoM riêngCI vẫn chứa0; không dùng số tạm để chọn
alpha hoặc bỏfold4. A/B chưa có matchedouter endpoints; khôngscore mới.

## Kiểm thử bản sửa và checkpoint

- **16testsPASS,21.441s** processmới. Regression cụ thể: allowance25h,
  cap12h/reserve900s, cácchunk[14400,14400,13500] dừngfit tại42300s=11h45
  khi allowance vẫn còn47700s; ledger khôngreset. Cácnhánhscheduler,
  snapshot, atomiclastgood, CPUtimeout và localFULLguard vẫnqua.
- **Fresh notebook smokeEXIT0,5.564s**, cap300s,2048train/512test thật từ
  smoke_inputs,CPU2threads/seed42/2folds. Synthetic feature-only endpoints,
  originalGPUlearners NOT_RUN/0model-scalar-fits; khôngqualityclaim.
- **Fresh checkpoint/verifier319checksPASS,63.709s**, khôngfit hoặc thực
  thi code nhận trong ZIP. CRC62entries/61indexedmembers/SHA; exactcontext,
  officialdata/canonicalIDs/folds;8queryreceipts và3nativepayloads thực.
  Realrestore56job/contextfiles;8queryreuse với write_scope bịcấm vẫn nguyên.
- Tínhlại độc lậpMann–WhitneyAUC/LL/Brier từngfold vàpooled, pairedCI bằng
  midranks khớpfrozen scorer trong1e-12. Đã lưupartialOOF699960IDs, fold4NaN.
- Actual updated notebook nhận ledger vàactivefold4. **Mọi codecell sau
  cấuhình giữ nguyênbyte** so với bản12/12, kể cảscheduler vàsourceguards;
  numericalengine4dae78...74907a6 unchanged. Cachekhônginvalidated.

Audit đầu vấp parsing chuỗi nhãn`0.0` bằngint; sửa chỉauditor sangfloat
trước khi xác minh binaryclasses rồi chạyprocessmớiPASS. Không đổi nhãn
CSV, notebooknumericcode hoặc cache để làmPASS. Faillog được giữ.

Chưa chạy continuationGPU trên Kaggle hoặc audit sau khi đủ5fold. Không
KaggleCLI/API/browser/upload/push/submit. Người dùng tự mở phiên vàRunAll.

Notebook SHA256:
`7a118c63aaf8a99610b5c29f629a300087abdf5a1abc611a9582cc1760c7a5ba`.
Scheduler SHA256 giữ nguyên:
`fadf659bba9043c87e74cc383faecc9628f96adb7e2da67c8de4a14746d5bea9`.
Evidence bảnsửa: `outputs/44_fixed_champion_validation/autorun_20261213_session_limit/`.
Evidence checkpoint/partialmetrics/verifiedcopy:
`outputs/44_fixed_champion_validation/received_20261213_autorun_timeout/`.
Screenshot và priornotebook/manifests được backup; nguyênbảnZIP user giữ nguyên.
