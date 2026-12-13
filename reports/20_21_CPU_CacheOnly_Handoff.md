# NB20 và NB21 bản CPU cache-only sau khi NB19 hoàn tất

**NB21 đã về:** OOF0,950858090624,thấp hơncontrol16016,696975ppm,cảbafoldâmvscontrol,
quyết địnhREJECT. Dừnghaihướngrank20đãthử,khôngkhuyếnnghịnộpcandidate20/21. Bước mới
là notebook23thửmộtblockriskconditionalAtomicSupport,chỉfitsmoothernhỏvàreusecache19.
Xem [kết quả21 và bàn giao23](21_Results_and_23_Feature_Handoff.md). Các hướngdẫn20/21
bên dưới đượcgiữlàmlịchsửbàngiao.

**Kết quả NB20 đã về, 30/11/2026:** audit `outputs_kaggle/results_h20.zip` PASS kỹ thuật,
nhưng candidate giảm14,503555ppm AUC OOF,3/3fold âm,quyết định REJECT; không khuyến nghị submit.
ZIP đủ input NB21. Bước tiếp theo là NB21CPU với competition+OutputNB20 cóZIP này; kiểm cả
H21vsH20 và H21vscontrol160 trước khi chọn submit. Xem
[báo cáo kết quả20 và hướng tiếp](20_Fixed_Rank20_FULL_results_20261130.md).

**Cập nhật 30/11/2026:** đã nhận và audit `outputs_kaggle/results_h19.zip` thật. Đủ OOF
699.960 dòng và test299.984 dòng, cả bốn scopes và fingerprint NB20 hợp lệ. Có thể dùng
chính ZIP này làm input NB20 CPU; NB20 dùng control160, không dùng candidate320. Candidate19
Public0,95236 chưa đủ bằng chứng thay Experimental0,95237. Xem
[báo cáo kết quả19](19_SmootherL2_FULL_results_20261130.md). Chưa chạy FULL20/21 hoặc đo runtime
Kaggle của bản CPU; các đoạn NOT_RECEIVED bên dưới mô tả trạng thái ở lần bàn giao trước.

Đã bỏ đường train nền tự động khỏi NB20. Cả NB20 và NB21 bản hiện tại chỉ đọc prediction
đã có và tính thống kê/rank; **không fit model, không dùng GPU, không dùng LLM**, embedding
ngôn ngữ, pretrained LM hoặc nhãn do LLM tạo. Thiếu cache thì báo chưa sẵn sàng và dừng.

NB19 được giữ nguyên SHA `2a1e7b0243982c0d69140172a58c4906b85fcd78a3024b7754d8b5435add1b0a`.
Không thay đổi phiên NB19 đang chạy trên Kaggle. Bản NB20 mới cần output NB19 để đổi lấy
việc không train lại nền; không còn đường cold-start độc lập như bản GPU cũ.

## Chạy theo thứ tự

| Notebook | Input | Accelerator | Công việc |
|---|---|---|---|
|19 đang chạy|Giữ nguyên phiên hiện tại|Giữ nguyên|Để hoàn tất OOF/full-refit và giữ caches|
|20_Experimental_Fixed_Rank20.ipynb bản mới|Competition + results_h19.zip FULL hoặc toàn bộ Output có runs/|CPU|Đọc caches, xác minh scope, dựng lại control160 và rank80/20|
|21_Experimental_Conditional_Rank20.ipynb|Competition + results_h20.zip từ20|CPU|So globalrank20 với conditionalrank20, không train lại|

Khi NB19 xong, import lại **bản NB20 mới** và chọn CPU. Không dùng gói smoke_ làm input
FULL. Nếu Kaggle tự giải nén ZIP, notebook tìm thư mục cache; nếu nhiều input cùng loại,
đặt CACHE_INPUT tại cell cấu hình. Không cần gắn riêng ZIP95.237 cho20 vì output19 đã
giữ CSV Experimental gốc.

NB20 cần các scope outer0/1/2 và full_refit có `l1_predictions.npz`,
`common_branches.npz`, `smoother_160.npz`, `scope_manifest.json`. Các score đã được19
tạo;20 không fit lại L1, GBDT, EBM, RealMLP hoặc smoother. Không import các estimator nặng.

Nếu NB19 chưa đủ test cache,20 xuất trạng thái `CACHE_NOT_READY_NO_TRAINING`; nó không
bắt đầu một lượt GPU/CPU training mới. Không publish payload sẵn sàng cho21 hoặc candidate
test nếu chưa đủ OOF/test. Nên đợi19 hoàn tất trước khi dùng20.

## Phép thử giữ nguyên

H20: phối `.8*midrank(Experimental-method) + .2*midrank(offset-XGB V2)` rồi đưa thứ hạng
hỗn hợp về thang xác suất của control bằng empirical quantile. Tỷ lệ20% cố định.
XGB vốn là một nhánh của ensemble, nên đây là tăng ưu tiên thứ hạng của nó, không phải
thêm một nguồn thông tin độc lập. Tie dùng midrank.

H21: giữ ratio20%, chỉ đổi phạm vi rank/quantile sang bốn nhóm predictor cố định:
`2*(cvv_retry_count>0) + any(six risk flags)`. FULL nhóm có ít hơn512 hàng giữ control
không chỉnh; SMOKE dùng8 để kiểm tra nhánh kỹ thuật. Không fit group/routing bằng nhãn.

Rank/CDF OOF chỉ tính trong từng outer-held batch riêng, không rank OOF concatenated
từ nhiều folds. Test xử lý riêng trên batch test không nhãn. Postprocessing phụ thuộc
batch, không phải suy luận độc lập từng hàng.

Các source/model cache phải khớp fingerprint đã giao, đúng weights24/24/14/20/2/16,
seeds/folds, fit/query IDs, nhãn và thứ tự branch. Control vẫn là phương pháp Experimental
train lại; không gán Public0,95237 cho vector refit mới. CSV gốc điểm0,95237 có SHA
`ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe` và được giữ riêng.
Không có source/OOF/CSV của file0,95239 trong ảnh nên không tuyên bố tái lập nó. A/B/C
lịch sử vẫn riêng, chưa có OOF phù hợp để chấm trực tiếp H20 so A/B.

## Output cần chọn

- NB20: `/kaggle/working/h20_rank20/results_h20.zip`; ứng viên `submission_h20_global_rank20.csv`.
- NB21: `/kaggle/working/h21_conditional_rank20/results_h21.zip`; ứng viên `submission_h21_conditional_rank20.csv`.
- `submission.csv` của cả hai vẫn là nguyên byte Experimental gốc0,95237, không phải file thử mới.

Tải hai gói ZIP về để phân tích trước khi chọn submit. Gate development không đổi:
pooled>=10ppm, macro>=5ppm, >=2/3fold dương, worstfold>=−25ppm, deltaLogLoss<=2e−6,
deltaAP>=−1e−4. H21 thêm điều kiện không giảm pooledAUC so Experimental-method.
SMOKE/partial không chọn winner. CI có điều kiện trên fitted scores, không phải độ bất
định toàn bộ refit/selection hoặc xác suất thắng Private.

## Vì sao lượt cũ tốn nhiều giờ

Log NB20 cũ cho thấy ba outer scopes đã trả về trước FIT L1 full_refit ở12800s. Bản cũ
dựng L1 năm folds cho từng outer scope rồi10folds cho full-refit; hai notebook chạy
độc lập không reuse thì lặp phần nền. Budget9h là mềm và chỉ kiểm tra giữa các fit,
không phải timeout cứng ngắt giữa hàm L1. Cảnh báo feature_names không phải lỗi vòng lặp.

Log Version1 bị hủy21528,4s và log phiên đang chạy tớiEBM9/9 ở22142,2s là hai cập nhật
trạng thái khác nhau; không đồng nhất chúng. Riêng10fitEBM trong log mới cộng1402,7s,
khoảng23,38phút. GLM/EBM dùng CPU;2GPU không tự tăng tốc các phần đó. Sau EBM còn meta/L2.

Gói local của người bạn ghi41,1phút cho sáu nhánh trên một holdout mới, nhiều thử nghiệm
chỉ fit nhánh thay đổi và dùng checkpoint. Chưa có benchmark cùng công việc/cùng cache
để khẳng định full cold-start20–30phút hoặc cáo buộc dùngLLM/làm giả từ tốc độ.

Đường mới bỏ các fit lặp lại khỏi20/21. Thời gian FULL bản sửa chưa được đo trên dữ liệu
người dùng; chỉ còn đọc/giải nén arrays, tính ranks và ghi/đóng gói. Không hứa một số phút
cố định dựa trên smoke.

## Model và feature engineering

Nền Public0,95237 đã là đối chứng mạnh. Chưa có bằng chứng nó tối ưu hoặc chỉ cần thêm
cột là tăng điểm. Ưu tiên tiếp theo khi có OOF19 là đọc các cặp fraud/non-fraud còn sai
thứ hạng, tìm biểu diễn/đặc trưng có thông tin bổ sung, fit biến đổi dùng nhãn trong
fold rồi đo delta ghép cặp. Regularization, blending và ổn định refit vẫn quan trọng.
NB20/21 hiện thử phối hợp dự đoán, không phải tạo feature mới. Không tối ưu theo một
ảnh leaderboard hoặc cam kết Public cao nhất.

## Xác minh đã chạy

Bản cache-only:20exit0 runner1,584s,21exit0 runner1,358s trong process mới CPU.
Fixture là prediction caches của H19SMOKE:2048IDtrain thật/34fraud và512IDtest thật;
model scores là proxy, không phải bằng chứng AUC FULL. Các phép đọc/hash/rank/certificates/
CVassignment/CSV/ZIP chạy thật. Source scan khôngLLM và probe importLLM bị chặn.

Đã kiểm ID/y/fold/coverage, seed/scope/source/weights, công thức rank, ties/permutation,
held-label invariance và không ảnh hưởng chéo fold. Đọc lại mọi CSV512ID duy nhất/đúng
mẫu/thứtự/schema/range/finite và CRCZIP; default submission giữ byte fixture gốc.
Thiếu một outer cache hoặc thiếu full-refit test cache đều bị chặn, không tự train và
không publish candidate/payload sẵn sàng. Static AST không có estimator.fit/fit_predict
hoặc run_layer1_gm_cv trong reader/NB21. FULL ngoài Kaggle bị từ chối.

NB19 không đổi. Source GPU cũ và handoff cũ được giữ trong outputs/22_cache_recovery/.
Full user caches, runtime FULL CPU, visual notebook viewer và independent reviewer
mới NOT_RUN. Không có KaggleCLI/API/browser/push/submit.

Evidence: `outputs/20_21_rank_research/smoke_final_verification.json` và records20/21;
`outputs/22_cache_recovery/smoke_cache_only_negative_test.json`,
`smoke_wait_for_h19_test.json`. Nếu phiên bị cắt, notebook22CPU có thể khôi phục OOF
từ caches và đóng gói cả l1_raw; chưa kiểm tra trên Output520,11MB thực vì chưa nhận file.
