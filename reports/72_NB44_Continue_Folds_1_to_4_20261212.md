# NB44 — notebook tiếp tục outer folds 1–4

**Cập nhật sau phiên fold 1 ngày 12/12:** ZIP mới có `PARTIAL_BUDGET_STOP`,
35/63 main units đã commit; fold 1 chưa xong. Dùng checkpoint mới khoảng
370 MB và giữ `FOLD_TO_RUN=1`. Chi tiết: [kiểm toán fold 1](75_NB44_Fold1_Partial_20261212.md).

Ngày bàn giao: 12/12/2026. Tiếp tục H54_FIXED_CHAMPION_VALIDATION đã chốt;
không đổi mô hình, feature, seed, canonical folds hoặc tỷ lệ blend.

Notebook: [44_NB37_Continue_Outer_Folds_1_to_4.ipynb](../notebooks/44_NB37_Continue_Outer_Folds_1_to_4.ipynb).
Mặc định chạy **outer fold 1**, giữ lại fold 0 từ checkpoint thành công.
Bản gốc `44_NB37_Fixed_Champion_Outer_Validation.ipynb` giữ nguyên byte.

## Gắn input và chạy lần này

Import notebook mới vào Kaggle, chọn **GPU Tesla T4**, Internet ON nếu thiếu
packages. Code dùng GPU0 và giới hạn CPU threads 4. Gắn đủ ba nhóm input:

1. Competition `playground-series-s6e11`.
2. FULL Output NB37 / `results_nb37.zip`, hoặc ba CSV đúng bản đã dùng:
   `submission_c68_original.csv`, `submission_mldl_rebuilt.csv`,
   `submission_c68_50_m50.csv`. ZIP NB44 23 MB không thay thế đủ ba CSV này.
3. Checkpoint mới nhất `results_nb44.zip` (369.554.380 bytes, fold 1 còn dở),
   SHA-256 `7edcbbb10d2c15fa6098a3ab0bfce066dc8b387c5c3b3e10f931aba18cc44711`.
   Có thể dùng ZIP trực tiếp hoặc thư mục giải nén/Output NB44. File
   `results_nb44_sucess.zip` 23 MB chỉ là mốc trước khi bắt đầu fold 1.

Cell cấu hình đã đặt:

```python
MODE = "AUTO"
FOLD_TO_RUN = 1
MAX_RUN_SECONDS = 14400
MAX_NEW_UNITS = 63
NB44_RESUME_PATH = ""
```

Để trống resume path khi chỉ gắn đúng một checkpoint phù hợp. Preflight
tự tìm nó và in đường dẫn. Nếu có nhiều bản, điền đường dẫn bản mới nhất
theo mục Input của notebook, ví dụ:

```python
NB44_RESUME_PATH = "/kaggle/input/<dataset-moi>/results_nb44.zip"
# Hoặc thư mục chứa run_context.json và jobs/:
# NB44_RESUME_PATH = "/kaggle/input/<dataset>/nb44_fixed_validation"
```

Không dùng `nb44_metrics.zip` để resume; không dùng ZIP tải toàn bộ kết quả
còn bọc bên ngoài recovery packet. Notebook không thực thi Python từ ZIP.
Mọi source huấn luyện cần chạy đã được nhúng trong notebook.

Môi trường phải khớp checkpoint. Engine kiểm data/source/package/GPU context
và dừng khi không khớp; không bỏ kiểm tra để nhận cache từ môi trường khác.

## Chạy tiếp đến đủ 5 folds

Mỗi invocation chỉ train **một** outer fold. Native unit có thể gồm nhiều
estimator fits; cap 63 units không có nghĩa chỉ 63 lần estimator fit.

| Kết quả phiên | Bước tiếp |
|---|---|
| `PARTIAL_BUDGET_STOP`, `SESSION PAUSED`, `stage_complete=false` | Gắn output mới nhất, giữ cùng `FOLD_TO_RUN` để resume. |
| `OUTER_FOLD_COMPLETE_FULL_INCOMPLETE`, `stage_complete=true` | Gắn output cộng dồn mới nhất, tăng fold lần lượt 1 → 2 → 3 → 4. |
| `FULL_OUTER_COMPLETE`, `full_outer_complete=true` | Đã đủ 5 folds / 699.960 dòng covered; đem output về phân tích. |
| `ERROR` hoặc traceback thật | Đem log và output về; không coi đây là budget pause hoặc fold đã hoàn tất. |

Sau mỗi phiên, nguồn resume là **output mới nhất**, kể cả khi chỉ hoàn tất
một phần fold. Sau fold 1 không quay lại ZIP chỉ có fold 0. Nếu vẫn gắn nhiều
output cũ, chọn rõ `NB44_RESUME_PATH`; notebook không đoán bản mới nhất.

Preflight chặn số fold ngoài 1–4, thiếu query pairs của các fold trước,
chọn lại fold đã có đủ hai query, input mơ hồ hoặc sai engine/SMOKE kind.
Preflight kiểm việc chọn input; engine gốc tiếp tục xác minh hash, context
và query identity. Checkpoint có một endpoint của fold hiện tại vẫn được
chấp nhận để resume. Không chọn thứ tự fold theo AUC đã nhìn thấy.

Giữ cap 4 giờ / 63 started units. Một fold có thể cần hai phiên; budget
pause có recovery hợp lệ được trình bày bình thường bởi driver đã sửa.
Outer fold 0 thực tế mất khoảng 5 giờ qua hai phiên; 4 folds còn lại ước
khoảng 20 giờ bổ sung, không phải thời gian bảo đảm.

## Output cần giữ và đem về

Trong `/kaggle/working/nb44_fixed_validation/`:

- `results_nb44.zip`: recovery cộng dồn để resume/chạy fold sau.
- `nb44_metrics.zip`: gói nhỏ để đọc report, không dùng làm checkpoint.
- `validation_summary.json`, `validation_report.txt`, `outer_oof.csv`,
  `fold_metrics.csv`, `fold_assignments.csv` và `jobs/`.

Nếu kernel bị ngắt cứng trước khi ZIP cập nhật, giữ cả Output folder để có
thể nhận atomic payloads đã commit mới hơn ZIP. `submission.csv` chỉ là bản
sao CSV tham chiếu lịch sử; lượt này không tạo candidate mới để submit.

## Kiểm thử đã chạy

1. Process mới chạy toàn bộ notebook qua `notebooks/run_smoke.py`, cap 300
   giây: **EXIT0, 2,573 giây**. Trước đó chuyển thư mục smoke cũ vào evidence
   backup trong workspace; không dùng cache cũ cho lượt smoke này.
   2048 train / 512 test thật từ `smoke_inputs/`, CPU 2 threads, seed42,
   2 outer folds. Endpoints là **synthetic feature-only fixtures**;
   original GPU learners NOT_RUN, 0 model/scalar fits. Không dùng AUC smoke
   để nhận định chất lượng mô hình.
2. Process mới `verify_continuation.py`: **131 checks PASS, 3,064 giây**.
   Đọc lại smoke OOF/CSV: đủ ID, đúng nhãn/schema/thứ tự, probabilities
   hữu hạn trong [0,1], công thức blend độc lập, fold metrics và hai ZIP
   có CRC/member hashes đúng. Replay query với export scope bị cấm vẫn
   giữ nguyên predictions và không dùng native units.
3. Đọc notebook bàn giao thực tế: engine/source/worker/adapter/driver giống
   bản đã chạy outer0; compile 26 adapted FULL source cells, không execute.
   Live function tampering bị chặn. Notebook không có outputs/execution counts.
4. Dùng engine của notebook mới restore **13 job/context files thật** từ
   ZIP thành công, đối chiếu SHA từng file. Auto discovery nhận thư mục
   FULL đã restore và không đếm ZIP bên trong nó thành input thứ hai.
5. Nhánh routing dùng metadata fixtures tổng hợp: thiếu input, nhiều input,
   chỉ rõ path, cùng fold còn dở, chuyển tiếp 2/3/4, thiếu fold trước,
   chọn fold đã xong, sai engine hoặc SMOKE kind. Engine restore từ chối
   packet giả thiếu payload và không ghi dở output. Các fixture này chỉ
   kiểm routing; không phải thêm predictions/OOF thật.

Lệnh đã chạy bằng bundled Python có NumPy/pandas:

```powershell
$pyNB44 = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
& $pyNB44 -X utf8 notebooks/run_smoke.py notebooks/44_NB37_Continue_Outer_Folds_1_to_4.ipynb --timeout 300
& $pyNB44 -X utf8 outputs/44_fixed_champion_validation/continuation_20261212/verify_continuation.py
```

Chưa chạy FULL GPU folds 1–4, discovery trên mount Kaggle thật hoặc kill
Linux process-group. Các phần này không được ghi PASS. Người dùng tự gắn
input, chạy FULL và đem output về; không dùng Kaggle CLI/API/browser/push/submit.

SHA-256 notebook bàn giao:
`fa78ad82d1fd8c74dfbf5e8e6a8667b9e9319293796b31942b1c828349d9f763`.
Engine không đổi:
`4dae78c72ba830f2077fbfe05623d7aa71f82488c870ab9876b76c6dd74907a6`.
Evidence: `outputs/44_fixed_champion_validation/continuation_20261212/`
gồm build script, preflight source, delivery manifest, verification script,
`smoke.log`, `verification.log`, `verification.json` và smoke backup cũ.

## Giới hạn diễn giải cho report

Giữ primary mean-fold delta AUC fixed50−C68; M/75 là secondary. CI DeLong
pooled có điều kiện theo fitted scores, không thay thế CI cho biến thiên
training/selection hoặc mean-fold. Chỉ đủ 5 folds mới báo whole outer OOF.
Không thay weight/recipe từ kết quả mới. Chưa có A/B matched outer endpoints.
NB37 Private 0,94893 / Public 0,95240 vẫn là score mới nhất user xác nhận;
field 0,94882 trong engine summary và pinned CSV thuộc mốc lịch sử. Lượt
validation này không tạo score mới hoặc gán score mới cho một SHA cụ thể.
