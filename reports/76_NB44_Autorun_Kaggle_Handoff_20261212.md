# NB44 — tự chạy các fold còn thiếu, allowance 25 giờ

**Cập nhật13/12:** phiên thực tế chạm trần12h. Notebook hiện tại đã sửa
cap phiên12h, dừngfit11h45; allowance25h/ledger giữ nguyên. ZIP mới đã đủ
folds0–3, chỉ cònfold4. Dùng [bàn giao resume fold cuối](77_NB44_Resume_Final_Fold_20261213.md)
và checkpoint mới64.9MB, không dùng starter bên dưới cho lượt tiếp này.

## Hai file bàn giao

1. [Notebook tự chạy](../notebooks/44_NB37_Auto_All_Folds_25h.ipynb).
2. [Gói input sẵn sàng resume](../outputs/44_fixed_champion_validation/autorun_20261212/starter_input/results_nb44_autorun.zip),
   360.524.911 bytes, từ checkpoint fold1 partial đã audit. Gói này đã có
   đủ ba CSV tham chiếu C68/M/50–50 nên không cần gắn riêng NB37 Output.

Notebook giữ nguyên numerical engine và recipe của NB44. Thay đổi là
scheduler tự chạy nhiều chunks/folds và tạo checkpoint trong lúc train.
Không thay feature, learner, seed, fold, alpha hoặc cách chấm validation.

## Cách chạy lần đầu

Import notebook vào Kaggle, chọn **GPU Tesla T4**, Internet ON nếu thiếu
packages. Gắn đúng hai input:

- Competition `playground-series-s6e11`.
- Dataset chứa ZIP input đã chuẩn bị ở trên, hoặc nội dung đã giải nén.

Giữ `MODE="AUTO"`, path trống nếu chỉ có một checkpoint, rồi **Run All**.
Notebook tự bắt đầu ở **fold1 còn dở**, giữ fold0/C68fold1 và các cache M.
Không cần chỉnh `FOLD_TO_RUN`. Nếu đang gắn nhiều phiên bản checkpoint,
đặt `NB44_RESUME_PATH` bằng đường dẫn chính xác của bản mới nhất.

Mặc định:

```python
TOTAL_GPU_BUDGET_HOURS = 25.0
SESSION_LIMIT_HOURS = 12.0
SAVE_RESERVE_SECONDS = 900.0
CHECKPOINT_EVERY_SECONDS = 300.0
CHUNK_SECONDS = 14400.0
```

25 giờ là allowance mới tính từ lần autorun này; các lần chạy thủ công
trước đó không bị cộng vào allowance mới. Ledger đi theo ZIP và được trừ
tiếp khi resume, không tự reset thành thêm 25 giờ ở mỗi phiên. Có thể hạ
`SESSION_LIMIT_HOURS` theo thời gian phiên thực tế được cấp. Mặc định mới
là12h theo timeout user vừa cung cấp; ngân sách tổng vẫn25h qua nhiều phiên.

Package còn thiếu được cài theo versions ghi trong checkpoint. Nếu package
đã có, Python, CUDA hoặc GPU khác context thì dừng trước khi fit; không
nới điều kiện nhận cache để chuyển tài khoản. CPU threads4; source dùng GPU0.

## Notebook tự làm gì

1. Kiểm source/data/environment, khôi phục đúng checkpoint và kiểm query
   đã commit trên canonical IDs. Tạo ZIP hợp lệ trước lượt fit đầu tiên.
2. Chọn fold nhỏ nhất chưa có đủ C68 và M; không nhìn AUC để chọn thứ tự.
3. Chạy frozen engine theo chunk tối đa4h/63 started native units. Nếu
   chunk hết giờ nhưng có tiến độ, tự resume cùng fold khi còn allowance.
4. Chuyển sang fold tiếp theo sau khi có đủ hai query. Không train lại
   endpoint đã có committed query hợp lệ.
5. Dừng trước session/allowance cap15phút để kết xuất. Một chunk không có
   tiến độ durable sẽ dừng `PAUSED_NO_PROGRESS`, tránh lặp unit4h vô hạn.
6. Chỉ đủ5folds/699960coveredIDs mới `FULL_OUTER_COMPLETE`. Lỗi thật vẫn
   fail sau khi cố giữ checkpoint; không đổi lỗi thành “hoàn tất”.

Mỗi native unit có thể gồm nhiều estimator fits. Hiện còn217 main units
(28 của fold1 và3×63 của folds2–4), cộng các helpers nằm trong recipe.
Ngoại suy từ resume1–2h và outer0 khoảng5h, còn khoảng16–17h để lên kế
hoạch; không bảo đảm thời gian hoặc mức tăng AUC.

## Khi hết thời gian hoặc đổi phiên/tài khoản

File cần tải về và gắn ở phiên mới:

```text
/kaggle/working/nb44_autorun/results_nb44_autorun.zip
```

Mang **cùng notebook + ZIP mới nhất + competition** sang phiên mới, chọn
cùng loại GPU/môi trường rồi Run All. Notebook tự chọn fold còn thiếu và
allowance còn lại. Giữ path trống khi chỉ gắn đúng một ZIP phù hợp.

ZIP được cập nhật mỗi5phút, chỉ từ manifest/query receipts đã commit.
Ghi ZIP tạm, kiểm hash/CRC rồi atomic replace. Nếu snapshot trùng lúc
compaction hoặc payload chưa ổn định, ZIP tốt trước vẫn được giữ.
Snapshot không sửa live model cache và không tranh ghi ZIP của engine.

Nếu phiên bị tắt cứng sớm, lấy ZIP gần nhất; unit chưa commit hoặc phần
commit sau snapshot cuối có thể phải chạy lại. Giữ cả Output folder nếu
muốn cứu atomic payloads mới hơn ZIP; có thể trỏ resume đến thư mục chứa
`run_context.json` và `jobs/`. Ledger ở thư mục autorun cùng cấp được đọc
khi nhận toàn bộ Output. Không dùng lại starter cũ để tiếp tục một phiên
đã tiến xa hơn; luôn lấy ZIP output mới nhất.

## Các output khác

Trong `/kaggle/working/nb44_autorun/`:

- `autorun_state.json`: status, completed folds, next fold, allowance đã
  charge, chunks và checkpoint sequence.
- `checkpoint_receipt.json`: SHA/kích thước của ZIP đã công bố gần nhất.

Trong ZIP có `autorun_state.json`, `autorun_report.txt`, context, query/
native caches và ba pinned reference CSVs. Không có Python hoặc child
train/test inputs để thực thi. ZIP giữa chunk có thể chưa kèm metric mới
nhất; đủ dữ liệu để dựng lại report khi resume. ZIP cuối phiên kèm metrics.

Báo cáo chuẩn nằm trong `/kaggle/working/nb44_fixed_validation/`:
`validation_summary.json`, `validation_report.txt`, `outer_oof.csv`,
`fold_metrics.csv`, `fold_assignments.csv`. `submission.csv` chỉ sao chép
historical reference, không tạo candidate mới để submit.

| Autorun status | Ý nghĩa |
|---|---|
| `FULL_OUTER_COMPLETE` | Đủ5folds và699960dòng; đem output về phân tích. |
| `PAUSED_BUDGET` | Đã đóng gói, dùng ZIP mới nhất để tiếp tục phần còn thiếu. |
| `PAUSED_NO_PROGRESS` | Chunk không có commit/query mới; đem log về để kiểm, không tự lặp tốn giờ. |
| `ERROR` | Lỗi thật; checkpoint trước vẫn được giữ nếu snapshot cuối không thành công. |

## Kiểm thử đã chạy thật

- **15 tests PASS, 6,960s** trong process mới. Bao gồm partial→cùngfold→
  nextfold; fixture điều phối5scopes bỏ qua fold0 rồi chạy1–4; allowance/
  session/reserve, ledger không reset, no-progress, error vẫn fail, input
  đã đủ không gọi runner. Fixture5scope chỉ tạo predictions theo ID,
  không train mô hình và không biến synthetic thành FULL evidence.
- Snapshot nền trong lúc runner làm việc; corrupt/unsafe/uncommitted/
  executable files bị chặn, ZIP tốt trước giữ nguyên; fake compaction
  thiếu query bị từ chối. CPU child thực commit payload rồi bị deadline
  kill; payload vẫn đóng gói và restore được. Host là Windows, chưa kiểm
  Linux process-group descendants của model worker.
- **Fresh whole-notebook smoke EXIT0, 2,675s**, runner cap300s,2048train/
  512test thật từ smoke_inputs,CPU2threads,seed42,2folds. Endpoints là
  synthetic feature-only fixtures, original GPU learners NOT_RUN,0fits.
  Smoke cũ được bảo toàn trước khi chạy mới; không dùng AUC smoke chọn mô hình.
- **Fresh delivery verifier:365checksPASS,38,222s,0model/scalarfits**.
  Notebook/engine pins; compile26adaptedFULLcells không execute; live
  tampering bị chặn. Đọc lại smoke CSV/OOF đúngID/schema/order/range,
  công thức odds độc lập, ZIP CRC/member hashes. Actual autorun entrypoint
  với completed smoke input không gọi chunk nào, query bytes không đổi.
- Real-data repack giữ nguyên53Mnumericpayloads và3committedqueries
  (outer0C68/M,outer1C68), original receipts/metadata giữ nguyên byte.
  Restore gói mới vào thư mục độc lập, xác minh mọi cache/receipt và replay
  queries với export scope bị cấm,0fits. Ba referenceCSV đủ299984sampleIDs,
  đúngschema/order/unique/finite[0,1]/pinnedSHA; nạp được từ chính mộtZIP
  mới khi thư mục search không chứa NB37 input khác.
- Starter có `READY_TO_RESUME`, `active_fold=1`, completed[0], allowance
  charged0s: CPU audit/đóng gói local không bị tính thành thời gian GPU mới.

Test harness lần đầu chưa load frozen chunk driver trước khi dựng session;
đã sửa harness. Verifier đầu cố dùng spy thay `write_scope` qua entrypoint
autorun và bị protocol guard từ chối đúng thiết kế; sửa verifier để kiểm
no-scope reuse ở endpoint và kiểm actual entrypoint riêng, guard giữ nguyên.
Các log fail được giữ; chỉ kết quả fresh EXIT0 kể trên được ghi PASS.

Chưa chạy FULL GPU folds1–4, chưa thử mount/session limit/đổi tài khoản
Kaggle thật hoặc kill Linux descendants. Không gọi các phần này là PASS.
Không KaggleCLI/API/browser/push/submit; người dùng tự upload và chạy FULL.

Lệnh đã chạy:

```powershell
$pyNB44 = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
& $pyNB44 -X utf8 outputs/44_fixed_champion_validation/autorun_20261212/test_autorun.py
& $pyNB44 -X utf8 notebooks/run_smoke.py notebooks/44_NB37_Auto_All_Folds_25h.ipynb --timeout 300
& $pyNB44 -X utf8 outputs/44_fixed_champion_validation/autorun_20261212/verify_delivery.py
```

## Nhận diện file và giới hạn report

Notebook SHA-256 bản bàn giao12/12 (bản cập nhật13/12 xem report77):
`51b4534f869b33608931c883261e91566b1cb8934caef5f049e4a4d6c4310b28`.
Starter SHA-256:
`3b04adfa801209c605ccf7ccd365795eb0febf39f44fe503874aef4282cb8f11`.
Numerical engine giữ nguyên:
`4dae78c72ba830f2077fbfe05623d7aa71f82488c870ab9876b76c6dd74907a6`.
Source checkpoint:
`7edcbbb10d2c15fa6098a3ab0bfce066dc8b387c5c3b3e10f931aba18cc44711`.

Evidence: `outputs/44_fixed_champion_validation/autorun_20261212/`, gồm
controller/build/test/verifier source, delivery manifest, tests_final15.log,
smoke_final.log, verification_final.log, verification.json, starter receipt
và smoke backups. Các notebook/ZIP/CSV nguồn giữ nguyên byte.

Gói starter chỉ có paired evidence của fold0; chưa có M/blendfold1 mới.
Metric chính vẫn mean-fold delta50−C68, M/75 phụ; pooledCI conditional không
bao gồm toàn bộ training/selection uncertainty. Không đổi weight theo điểm.
A/B chưa có matched outer endpoints. NB37 latest user score .94893/.95240
vẫn tách khỏi field lịch sử .94882 trong engine và không có leaderboard score mới.
