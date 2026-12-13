# H19 — Chạy thử smoother L2 320 trên phương pháp Experimental

Notebook bàn giao: `notebooks/19_Experimental_SmootherL2_320.ipynb`.
Mốc Public 0,95237 được người dùng xác nhận là **Experimental AtomicV2 TripleSmooth**, SHA
`ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe`.

## Thay đổi được thử

Chỉ tăng `design_penalty` của smoother từ 160 lên 320. Tỷ lệ L2 thực tế vẫn được nhân
với `n_fit/466640`; intercept vẫn miễn phạt. Giữ nguyên AtomicSupport V2, bốn khối
tương tác, các nhánh và weights 24/24/14/20/2/16, hệ số cộng smoother .24.

Đây là giả thuyết giảm phương sai của correction. Smoother trước tăng 43,85 ppm trên
Dual ở Outer3 nhưng CI của phần tăng trên split 194739 chứa 0. Ledger 98 bản ghi chưa
thấy phép so 160/320. Không coi penalty lớn hơn mặc nhiên tốt hơn; chỉ có đúng hai mức
đã khóa, không tìm kiếm hàng loạt sau khi xem kết quả.

Control được train lại theo phương pháp Experimental bằng ba source nền đã nhúng
trong notebook17 cộng source V2/smoother của ZIP mới. Sáu nhánh dùng chung giữa hai
arms, candidate chỉ thêm một fit smoother cho mỗi scope. Source V2/smoother đúng hash
byte gốc; source upstream của người bạn chưa có đủ để chứng thực cùng binary module.
Vì vậy, **không gán Public 0,95237 cho control refit**, không hứa tái lập từng byte.
Notebook lưu đối chiếu prediction với CSV gốc và chênh absolute AUC so số tác giả báo
để kiểm tra portability; OOF gốc thiếu nên chưa so ghép cặp được với vector người bạn.

## Chạy trên Kaggle

1. Import notebook19.
2. Gắn input competition `playground-series-s6e11` gồm train/test/sample submission.
3. Gắn CSV Experimental gốc hoặc ZIP `S6E11_Final_Results_95.237.zip`. Nếu Kaggle đã
   giải nén ZIP thành thư mục, notebook tìm CSV theo đúng tên và kiểm tra SHA.
4. Chọn GPU. Bật Internet nếu cần cài package còn thiếu. Notebook chỉ cài package thiếu,
   không tự nâng cấp thư viện sẵn có; lưu environment thực tế. Source đã tự chứa.
5. Giữ MODE AUTO, RUN_FOLDS [0,1,2], MAKE_TEST_PREDICTIONS True và Run All.

Nếu nhiều input cùng tên, đặt DATA_DIR và WINNER_PATH tại cell cấu hình. Mỗi fit L1
có thể kéo dài; budget mềm chỉ được kiểm tra giữa các fit, không ngắt model đang chạy.
Không có ước lượng runtime FULL đã đo cho H19; lần đầu không có cache có thể tốn nhiều giờ.

FULL tạo ba outer folds seed 2027 và full-refit. L1 có năm folds bên trong mỗi outer
fit, 10 folds cho full-refit, inner offset ba fold. Không thêm holdout15% ở lượt này.
Các cặp EDA lịch sử và meta-stack kế thừa vẫn có giới hạn đã ghi trong audit; đây là
phép đo development, chưa là xác nhận Private hoặc holdout hoàn toàn mới.

## Đọc và chọn đúng output

Output ở `/kaggle/working/h19_smoother_l2/`:

| File | Ý nghĩa |
|---|---|
| `results_h19.zip` | Gói cần tải về để phân tích; gồm manifest, source, OOF, branch logits, L1 margin và smoother checkpoints |
| `experiment_summary.json` | Coverage, gate, decision, paired metrics, CI có điều kiện và test portability |
| `submission_candidate_smooth_l2_320.csv` | Ứng viên mới để cân nhắc thử, chưa có điểm public |
| `submission_control_reproduced.csv` | Control penalty160 được train lại |
| `submission.csv` | Nguyên byte Experimental gốc đạt0,95237, không phải candidate mới |
| `submission_original_experimental_095237.csv` | Bản sao nguyên byte đối chứng đã nộp |

Gate development đăng ký trước: pooled delta>=15ppm; macro>=10ppm; ít nhất2/3fold dương;
không fold nào<-25ppm; deltaLogLoss<=2e-6 và deltaAP>=-1e-4. Không thay gate sau khi xem
kết quả. KEEP_FOR_FURTHER_VALIDATION chỉ là tín hiệu đáng xác nhận tiếp; không tuyên bố
đã vượt Public/Private. REJECT/INCONCLUSIVE đều được lưu. SMOKE và partial folds không
chọn winner. Candidate vẫn được xuất riêng khi đủfold và full-refit hoàn tất để chủ dự
án có kết quả review được; không tự submit hoặc thay CSV gốc.

OOF có đủ ID/nhãn/fold/coverage cùng control/candidate logit và correction160/320.
CI là paired fixed-score placement/DeLong, không bao gồm toàn bộ bất định refit hoặc
chọn mô hình. Không dùng điểm từ mẫu smoke để chọn winner.

## Cache và thời gian local so với Kaggle

Các log hiện có cho thấy hai công việc khác nhau:

- Báo cáo local dùng RTX4060, ghi 41,1 phút cho sáu nhánh trên **một outer holdout mới**.
  Nhiều thí nghiệm khác chỉ fit nhánh thay đổi và dùng lại control/checkpoint. Báo cáo
  cũng ghi có công việc chạy song song.
- Kaggle notebook17 dùng TeslaT4, threads6, chạy **ba outer folds, holdout15% fit riêng
  và full-refit**. Bên trong các scope lại có CV tầng1. Không có cache gắn vào thì phần
  nền phải fit lại; chi phí này lớn hơn riêng một lượt thử feature/smoother.

Do đó không thể lấy hai tổng thời gian để kết luận Kaggle hay GPU T4 chậm hơn một hệ số
cụ thể. CPU, RAM, thư viện, thiết bị và mức song song cũng có thể ảnh hưởng, nhưng chưa
có benchmark cùng công việc/cùngcache để tách tác động của chúng.

H19 giảm lặp bằng cách dùng chung L1/sáu nhánh cho hai arms và bỏ holdout15% riêng.
Nếu có **toàn bộ output notebook17 chứa runs/**, gắn làm input rồi điền REUSE_NB17_DIR.
Notebook chỉ reuse L1, CatBoost, spline, RealMLP khi ID/nhãn/scope/source/L1 settings và
environment tương thích. ZIP kết quả cũ chỉ gồm CSV/summary chưa đủ để reuse cache.
Các nhánh V2 vẫn phải fit vì notebook17 chưa có chúng.

Để resume H19, gắn output H19 trước và điền RESUME_H19_DIR trỏ tới thư mục chứa runs/.
results_h19.zip gồm prediction caches cần reuse; không đóng raw L1 intermediate lớn.
Không dùng cache SMOKE cho FULL. Output cũ ở root được chuyển sang previous_runs/ để
tránh candidate cũ lẫn vào lần chạy partial hoặc lỗi.

## Kiểm tra đã chạy

- SMOKE CPU trong process mới qua `notebooks/run_smoke.py`, exit0, **2,102 giây** trong
  runner ở lần cuối; 2.048 train thật, 34 positive, 512 test thật, hai fold, seed42.
- **Thật:** AtomicSupport V2, SmoothDesign, SciPy ridge-offset ở cả penalty160/320,
  ghi/đọc lại CSV, hashing, OOF ID/y/fold/coverage, ZIP CRC và đóng checkpoint.
- **Mô phỏng:** L1 và sáu nhánh nặng dùng numeric proxy để kiểm tra luồng kỹ thuật.
  Không báo điểm proxy như bằng chứng tăng chất lượng mô hình.
- PASS cho batch invariance của Atomic, key không phụ thuộc nhãn held khi giữ scope
  cố định, key đổi khi nhãn fit đổi, AUC có tie, delta score chỉ do hai correction và
  submission mặc định giữ đúng byte fixture gốc.
- Đọc lại bốn CSV: đủ512 ID duy nhất, đúngsample/order, hai cột, finite trong[0,1].
  Source V2/smoother nhúng khớp SHA byte gốc; ZIP smoke hợp lệ, có L1/branch/smoother cache.
- Guard FULL ngoài Kaggle chạy thực tế và từ chối. Mọi lời gọi core FULL đã đối chiếu
  tĩnh chữ ký hàm. Heavy FULL, reuse17 trên cache thật và notebook viewer visual QA
  **NOT_RUN**. Không có independent reviewer mới cho H19.

Local thêm tiền tố smoke_ cho CSV/tóm tắt. SciPy1.16.3 được cài riêng vào
`outputs/19_smoother_l2/local_deps`, không nâng cấp Python chung. Notebook có output
SMOKE đã lưu, không có kết quả FULL giả.

Lệnh:

```text
python -X utf8 notebooks/run_smoke.py notebooks/19_Experimental_SmootherL2_320.ipynb --timeout 300
```

Bằng chứng: `outputs/19_smoother_l2/smoke_execution_record.json`,
`smoke_csv_and_artifact_verification.json`, `smoke_static_review.json`, stdout/stderr;
output thực ở `outputs/smoke/19_Experimental_SmootherL2/`.
