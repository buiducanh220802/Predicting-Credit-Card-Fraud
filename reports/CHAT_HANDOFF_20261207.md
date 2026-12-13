# Bàn giao ngắn — S6E11, 07/12/2026

> **Bản bàn giao hiện hành: [CHAT_HANDOFF_20261208.md](CHAT_HANDOFF_20261208.md).**
> NB37 FULL đã nhận; mốc private mới là **50/50 = 0,94882**. Nội dung bên dưới
> giữ lịch sử 07/12 và các bổ sung. Dùng bản08/12 cùng prompt mới để tiếp tục.

## Mục tiêu

Cải thiện **private score** so với Ultimate champion **0,94861**, public **0,95158** (điểm do người dùng cung cấp). Không coi CV/public tăng là bằng chứng private tăng. Người dùng quan tâm khả năng tổng quát và muốn thử CSV thực tế khi có phương án hợp lý.

## Champion đã được đọc

- Notebook gốc: `outputs/ultimate_private_audit_20261204/drive_notebook.ipynb`.
- CSV champion: `outputs/ultimate_private_audit_20261204/drive_submission.csv`.
- Pipeline **đã chạy 5-fold OOF**, seeds `42,137`, rồi **full refit trên 100% train**. Test phối **70% full refit + 30% fold average**, sau đó áp dụng stacker.
- Bốn pillar cuối: `enh_dense_glm`, `enh_prunedte_res_cb`, `enh_prunedte_res_lgb`, `stand_lgb_ms`.
- Output gốc ghi OOF AUC `0,951172`. Meta-CV tái sử dụng OOF toàn cục, **không fully nested**. Notebook gốc tính OOF nhưng không xuất vector OOF từng dòng; không nói rằng champion chưa có OOF.
- Các mốc Grandmaster A và blend B vẫn riêng theo `AGENTS.md`; chưa có kết luận ứng viên vượt A/B/C bằng OOF đồng nhất.

## Những hướng đã thử

NB30 thử 5 hướng, timeout 12 giờ. NB31 đọc lại cache, không train. Kết quả hai folds đầu: H30/H31 hơi giảm; H32/H34 vi phạm ngưỡng giảm từng fold; H33 tăng nhỏ nên được kiểm chứng tiếp.

NB32 so đối chứng/H33, đã hoàn thành outer0–3. H33 tăng ở hai folds phát triển nhưng giảm ở cả hai folds xác nhận:

- Fold2: `−0,00000312`; fold3: `−0,00001532`.
- Gộp 4 folds: đối chứng `0,95249116`, H33 `0,95248931`.
- Tiêu chí xác nhận yêu cầu thắng 2/3 folds. Đã thua 2 folds nên **H33 bị loại dù fold cuối có thắng**. Không cần chạy tiếp NB32 để chọn H33; không nới tiêu chí.
- Output mới nhất: `outputs_kaggle/h33_metrics.zip`, `outputs_kaggle/results_h33_validation_new.zip`.
- Chi tiết: `reports/34_H33_Confirmation_Decision_20261207.txt`.

## NB35 — FULL đã nhận và phân tích sau bàn giao

Người dùng muốn thử huấn luyện toàn bộ dữ liệu. Đã giải thích champion vốn có full refit; phép thử mới là **đổi tỷ lệ dự đoán 70/30 thành 100/0**, giữ bốn pillar và dùng cùng mô hình/stacker cho cả hai CSV.

- Notebook: **`notebooks/35_Champion_FullRefit_Only.ipynb`**.
- Đã smoke CPU thành công `8,785 giây`, 2.048 train/512 test, 2 folds/seed42; **9 kiểm tra PASS**, có review source.
- Trạng thái lúc bàn giao là chưa chạy FULL. Sau đó đã nhận **outputs_kaggle/result_NB35.zip**, FULL_COMPLETE_EXPERIMENTAL, 8.319,226 giây, 12 bundle, đủ 699.960 train/299.984 test.
- Người dùng đã xác nhận đúng tên CSV: **100/0 private 0,94858 / public 0,95167**; **70/30 chạy lại private 0,94861 / public 0,95159**. Champion gốc private **0,94861** / public **0,95158**. NB35 không vượt champion; giữ bản gốc. 70/30 mới chỉ hòa private ở 5 chữ số hiển thị.
- Đã kiểm độc lập official sample/nhãn/ID/fold, 12 cache, tái tạo OOF/thành phần test, công thức 70/30, CRC ZIP trong/ngoài và CSV. Original/default byte-exact; max lỗi tái tạo logit 7,1054e-15. Không fit estimator local. Báo cáo **reports/36_NB35_FULL_Decision_20261207.txt**, evidence **outputs/35_full_refit_only/received_20261207/independent_analysis.json**.
- Kiểm tra hồi cứu từ cache đối chứng outer2/3: 100/0 giảm AUC gộp `0,00002177` so với 70/30. Đây là bằng chứng bất lợi, không phải kết luận private; ứng viên được chuẩn bị như phép thử thực tế theo yêu cầu người dùng.
- Kaggle: **T4 ×2**, input **dữ liệu cuộc thi + CSV Ultimate champion gốc**. Không cần cache H30/H33. Source đã nhúng, không cài package/download trong notebook.
- Output `full_refit_probe/`:
  - `submission_full_refit_only.csv`: ứng viên cần thử.
  - `submission_hybrid70_rerun.csv`: đối chứng cùng lần huấn luyện; cần so điểm để tách tác động tỷ lệ khỏi sai khác tái lập champion.
  - `submission_original_champion.csv` và **`submission.csv` giữ nguyên champion gốc**.
  - `results_full_refit_probe.zip`: checkpoint để resume nếu PARTIAL.
- Đã xuất raw base OOF và legacy meta-CV, ghi rõ không fully nested; pooled legacy metaCV đã tính lại 0,9511614835. FULL thực tế 8.319,226 giây; cấu hình có giới hạn 12 bundle mới và guard 8 giờ trước bundle tiếp theo.
- Code/evidence: `outputs/35_full_refit_only/`; đọc `verification.json` và `existing_oof_check.json`.
- Hướng dẫn: `reports/35_FullRefit_Submission_Probe_20261207.txt`.

## NB36 — đã tạo, smoke-test và bàn giao

H36: thêm một bản lặp cho mỗi cấu hình champion hiện có (2 -> 4 encoder seeds), giữ tỷ trọng hai cấu hình 50/50 và production 70/30. Đã khóa thêm **73/181**; control42/137, candidate42/137/73/181. Source dùng ngưỡng seed để chọn LGB4/6 lá, CBdepth4/5 và rounds: không thêm seed bất kỳ làm đổi tỷ trọng cấu hình, hoặc gọi chênh42/137 là seed variance thuần. H33 không được mở lại.

- Notebook **notebooks/36_Champion_Balanced_Replicas.ipynb**, source tự chứa; original cells4/6/8/10 khớp NB35 nguyên văn.
- Fresh smoke EXIT0 **15,810giây**, CPUthreads2,2048train512test,2folds,onebase42,7bundle thật; **20kiểm tra PASS**. Hai arm alias trong smoke; không đo lợi ích4seed. Real4seed/FULLGPU/private chưa chạy.
- FULL paired nested outer5/meta5SKF42. Meta seed=base+meta_fold,scale.8; outer-refit=base+outer,scale1; production base+900,scale1.25. Gate đủ5fold: pooled>=20ppm,macro>=10ppm,>=3wins,worst>=-50ppm. Chỉ tạo candidate production sau gate pass; defaultsubmission vẫn champion gốc.
- Kaggle **T4x2**, dữ liệu cuộc thi + originalchampionCSV; khuyến nghị input outputNB35 đã biết để tiết kiệm fit. Không cần H30/H33. Source/cache/ID/y/X/query/môi trường được kiểm trước reuse.
- Mỗi lượt12newbundles/guard8h; PARTIAL là bình thường. Toàn lịch120validation+4productionunique bundles trước reuse. NB35 có thể cấp10outer-refit+2full-refit, không cấp nestedmetaOOF. FULLruntime chưa đo và có thể nhiều phiên.
- Output **nb36_replicas/nb36_metrics.zip** đem về phân tích; giữ **results_nb36.zip** hoặc fullOutput để resume cùngnotebook/môi trường/input. CSV ứng viên có điều kiện **submission_candidate_replica4.csv**, đối chứng **submission_control_replica2.csv**. Không submit defaultsubmission để thửH36.
- Một reviewer độc lập tìm3điểm Important về exports/live parameters/nativechecksums; root đã sửa theo RED→GREEN. Verification **outputs/36_replica_bagging/verification.json**. Hướng dẫn **reports/36_Balanced_Replicas_Kaggle_Handoff_20261207.txt**. Chỉ sửa cấu hình cell2.

## C68 mới và NB37 tái tạo ML/DL để blend — đã bàn giao

Người dùng đưa Drivefolder mới, đã kiểmactualnotebook/CSV/summary/ledger. Champion
cải tiếnC68 private **0,94868** / public **0,95163** cóCSV SHA256
**8dc97054271df775f4b0ea266934ef8f75de319aac8b348c2956610cfa2e60bb**.
Đây là8pillar mới, sourceOOF0,951198,khác4pillarC61 cũ. Các report bênDrive vẫn
mô tảC61 nên cần dùngcurrentnotebook+summary+EXP041. Bảnsource giữ ở
outputs/champion94868_drive_audit_20261207/received/notebooks/ vàCSV ởreceived/root/.

Người dùng chốt chỉblendC68 vớiML/DL của thành viên (private cũ0,94862/public0,95157),
không blendvớiC61. M62chỉ còn source, thiếuCSV/trọng số; phải retrain trênKaggle.
Phân tích reports/38_Champion94868_MLDL62_Blend_Assessment_20261207.txt.

- Notebook mới duy nhất **notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb**.
- FULLgiữ nguyên14sourcecodecellsMLDL10foldSKF2026/seeds11,42,137/RealMLP3epochs16ensemble/
  EBM1024/XGB/meta50/50vàproductionCV-refit50/50. Chỉ operationalrouting/atomiccache/guard.
- Gắn **competitionCSV + exactC68CSV**, **T4x2**, Internetnếu package thiếu.
  Không cầnsourceinput hoặcDrive/runtime script. defaultsubmission vẫnC68 nguyênbyte.
- SauMrebuiltfullcomplete xuất **submission_c68_75_m25.csv** và
  **submission_c68_50_m50.csv** trênlogit; **submission_mldl_rebuilt.csv** để đo riêng.
  Không gánprivate0,94862 choMrebuilt. Chưa có C68/blendOOF phù hợp, không tạo từtest/refit.
- Default60newmainunits/8hguard;51mainunits trướcreuse. PARTIALcócheckpointnative;
  giữwholeOutput/**results_nb37.zip**, gắnlatestoutputđểresume cùngcode/data/environment.
  Mang về **nb37_metrics.zip** sau chạy, lognếulỗi.
- Freshsmoke **1,528giây**,16behaviorchecksPASS,5CSV512IDreadback. Chỉ phầnblend/orchestration:
  realC68subset+syntheticMseed42,CPU2threads; **model training NOT_RUN** vìlocalthiếu
  torch/interpret/pytabkit/matplotlib. Numericcache/ZIP tests là mô phỏng, khôngGPUreplay.
- Reviewđộc lập không thực hiện được doaccountusage limit; root đãself-review vàtestRED→GREEN
  các vấn đềcache/lifecycle. KhôngclaimindependentPASS. FULLcài dependency/họcmôhình/GPU/private
  vẫnchưa chạy. Hướng dẫn **reports/37_MLDL_Rebuild_Blend_Kaggle_Handoff_20261207.txt**;
  evidence **outputs/37_mldl_blend/verification.json**. Đây là trạng thái lúc bàn giao
  07/12; kết quả FULL nhận 08/12 được ghi bên dưới.

## NB37 FULL nhận 08/12/2026 — mốc đã đo mới 0,94882

Đã nhận **outputs_kaggle/nb37_metrics.zip** và **results_nb37.zip**. Kiểm toán
CRC/SHA/CSV/OOF/cache độc lập bằng số, không fit lại mô hình: **553 kiểm tra PASS**,
18,281 giây. Artifact FULL hoàn tất 51 main units, 81 cache, 699.960 train/
299.984 test, 10 folds/encoder11,42,137; runtime ghi nhận khoảng 3 giờ 50 phút.
Notebook NB37 và các nguồn gốc giữ nguyên. Hướng dẫn bàn giao cũ chỉ phản ánh
smoke trước khi nhận FULL; hiện đã có output huấn luyện thật do người dùng gửi.

Người dùng xác nhận điểm PRIVATE của đúng tỷ lệ C68 / ML-DL:

- **75/25: 0,94880**, tăng **0,00012** so với C68 0,94868.
- **50/50: 0,94882**, tăng **0,00014**; tốt nhất trong các file đã báo điểm.
- **M_rebuilt riêng: chưa có điểm**. Không gán 0,94862 của CSV ML/DL cũ cho file mới.

CSV thực tế sao chép nguyên byte tại **outputs/37_mldl_blend/received_20261208/**.
Mốc đã đo mới là **submission_c68_50_m50.csv**, SHA256
**fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0**.
best_measured_reference.json ghi nhận file/SHA/nguồn điểm. **submission.csv vẫn
là C68 0,94868 nguyên byte**, không phải bản50/50. 75/25 SHA d1d00d85...;
M_rebuilt SHA dfc7168c...; xem audit_result.json để lấy đầy đủ.

M OOF tính lại **0,9517736692**, LL0,0438000824; đủ nhãn/ID và foldSKF10seed2026.
Đây vẫn là legacy metaCV dùng global baseOOF, chưa fullynested; không phải OOF
cho productionCV/refit hoặc blend. Chưa có C68OOF tương thích. Test C68-vs-M
Spearman **0,9935937292**, top2% đổi337ID mỗi phía; chỉ là độ khác dự đoán.

Giữ50/50 làm mốc đã đo, chưa khẳng định tối ưu hay ý nghĩa thống kê của
chênh0,00002 với75/25. Nếu cần phép đối chứng tiếp, dùng ngay file riêng
**submission_mldl_rebuilt.csv** có sẵn; chưa cần notebook hoặc train mới.
Không quét tỷ lệ/fit đường cong theo3điểm private. Muốn chọn tỷ lệ cho khả năng
tổng quát cần validation C68+M tương thích, có cách xử lý meta/refit phù hợp.
Chưa tạo notebook tiếp theo, NB36FULL vẫn chưa nhận, H33 vẫn bị loại.
Report **reports/40_NB37_FULL_Results_20261208.txt**, logR40 và evidence
**outputs/37_mldl_blend/received_20261208/audit_result.json**.

## Tiếp tục ở chat mới

Đọc `AGENTS.md`, `START_HERE.md`, bản bàn giao này, hướng dẫnNB37 và cuối `reports/experiment_log.md`.
NB37 đã nhận FULL và kiểm toán theoR40; **50/50 đạtprivate0,94882 do người dùng báo**.
Ưu tiên đọc reports/40_NB37_FULL_Results_20261208.txt và best_measured_reference.json;
chưa có điểm M_rebuilt riêng hoặc C68OOF tương thích. NB36FULL vẫn chưa được cungcấp.
Khôngđổi/tựchạy lạiNB35/H33 hoặc tạoH36trùng. Chỉ ghi nhận điểm của đúngCSV;
sourceOOF/public không chứng minh private tăng, điểmM cũ không chuyển sangM mới.

Giữ bản gốc. Không lặp H33 đã loại. Mỗi lượt một notebook độc lập, một thay đổi có căn cứ; tuân thủ smoke CPU và giới hạn trong `AGENTS.md`. Người dùng tự chạy và submit trên Kaggle; không dùng Kaggle API/CLI/browser. Môi trường Python local thay đổi theo cập nhật app, dùng tool tìm runtime hiện hành; dependency riêng của NB35 nằm trong `outputs/35_full_refit_only/deps/`.
