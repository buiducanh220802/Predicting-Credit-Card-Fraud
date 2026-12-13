# Cách đọc lại output và chạy notebook 37

[Về tổng quan](PROJECT_OVERVIEW.md) · [Pipeline](02_models.md#s6) · [Các mốc lịch sử](03_timeline.md)

Mục lục: [8. Mục tiêu tái lập](#s8) · [8.1 Input và thứ tự](#inputs) · [8.2 Môi trường](#environment) · [8.3 Chạy trên Kaggle](#kaggle) · [8.4 Output](#outputs) · [8.5 Resume](#resume) · [8.6 Local smoke thực tế](#smoke) · [8.7 Lỗi thường gặp](#errors) · [8.8 Tái lập nhánh lịch sử](#history).

<a id="s8"></a>
## 8. Chọn đúng mục tiêu tái lập

Có ba công việc khác nhau:

| Việc muốn làm | Cần gì? | Kết luận có thể có |
|---|---|---|
| Nhận diện đúng bài 0,94882 | CSV đã nhận, SHA và báo cáo điểm | Xác minh đây là file nào; không cần train |
| Tính lại công thức blend | C68/M_rebuilt CSV của đúng lần FULL | Kiểm được prediction 50/50/75/25; không tính được AUC test thiếu nhãn |
| Tái huấn luyện M | NB37 + official train/test/sample + exact C68 CSV + GPU/packages | Có M mới và blend mới; không bảo đảm file/điểm nguyên byte như lần cũ |

Nguồn: NB37 cell 0,6,8; [reports/40_NB37_FULL_Results_20261208.txt](../40_NB37_FULL_Results_20261208.txt). Không cần chạy lại chỉ để thuyết trình về kết quả hiện có.

<a id="inputs"></a>
### 8.1 Input bắt buộc và thứ tự chạy

**Để chạy NB37, không cần chạy tuần tự notebook 00–36.** Notebook tự chứa source M. Chỉ cần:

1. `notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb`.
2. Official `train.csv`, `test.csv`, `sample_submission.csv` trong input cuộc thi `playground-series-s6e11`.
3. C68 CSV nguyên byte, tên gốc `Pure ML and Deep Learning Fraud Detection Pipeline.csv`, SHA-256 **`8dc97054271df775f4b0ea266934ef8f75de319aac8b348c2956610cfa2e60bb`**.

Nguồn: [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), cell 0 và 8; [reports/37_MLDL_Rebuild_Blend_Kaggle_Handoff_20261207.txt](../37_MLDL_Rebuild_Blend_Kaggle_Handoff_20261207.txt).

Bản C68 hiện có tại [received/root/Pure ML and Deep Learning Fraud Detection Pipeline.csv](../../outputs/champion94868_drive_audit_20261207/received/root/Pure%20ML%20and%20Deep%20Learning%20Fraud%20Detection%20Pipeline.csv), và bản nguyên byte trong output NB37 tên `submission_c68_original.csv`. Có thể đổi tên file nếu giữ byte. Không dùng C61 cũ, NB35 refit-only, CSV NB24 hoặc Experimental95.237 thay cho C68. Không cần token Kaggle, Drive access, notebook nguồn M riêng hoặc source Python phụ làm input.

Nếu mất C68 CSV, repo có source C68 để nghiên cứu, nhưng việc train lại nó tạo một endpoint mới có thể khác file đã đo. Lượt onboarding này không chạy hoặc chứng thực FULL source C68, nên không đưa ra một lệnh tái tạo nguyên byte chưa được kiểm.

### Dấu vân tay dữ liệu của lần FULL NB37 đã nhận

| File | SHA-256 |
|---|---|
| train.csv | `87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5` |
| test.csv | `10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0` |
| sample_submission.csv | `13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa` |

Nguồn: [run_summary.json](../../outputs/37_mldl_blend/received_20261208/run_summary.json), `context.inputs`; tính lại local tại [_audit/data_profile.json](_audit/data_profile.json). Hash khác có thể do bytes khác kể cả giá trị số đọc ra giống nhau; source M khai thác chuỗi thập phân nên không tùy tiện lưu lại input qua Excel/pandas.

<a id="environment"></a>
### 8.2 Môi trường và tài nguyên

| Thành phần | Contract/hướng dẫn trong NB37 | Lần FULL thực nhận |
|---|---|---|
| Accelerator | Chọn GPU T4x2; source dùng một GPU | Tesla T4; không chứng minh train phân tán hai GPU |
| CPU threads | `min(6, os.cpu_count() or 4)` ở source; wrapper giới hạn threadpool | n_jobs=4 |
| Python | Không pin một version chính xác trong cấu hình người dùng | 3.13.16 |
| NumPy / pandas / SciPy | Có import được | 2.1.3 / 2.3.3 / 1.16.3 |
| scikit-learn | >=1.6 | 1.6.1 |
| XGBoost / LightGBM | >=2.1 / >=4.5 | 3.4.1 / 4.6.0 |
| PyTorch | Có CUDA khả dụng | 2.11.0+cu130, CUDA13.0 |
| pytabkit / interpret | >=1.6 / >=0.6 | 1.8.0 / 0.7.8 |
| matplotlib | >=3.8 | 3.10.0 |
| threadpoolctl | Có để giới hạn luồng | 3.7.0 |
| packaging | Wrapper dùng để so phiên bản | Không có version riêng trong environment dict được lưu |

Nguồn: NB37 cell 8, `training_environment`; `run_summary.json`, `context.environment`. Đây là **cấu hình nguồn và phiên bản đã quan sát**, không phải lời đảm bảo các phiên bản mới hiện nay sẽ tương thích. Lượt tài liệu không tra registry hoặc cài package mới.

NB37 có `ALLOW_INSTALL_MISSING=True`: trên Kaggle chỉ cài package còn thiếu hoặc thấp hơn minimum. Nếu package đã import bị đổi sau cài, wrapper yêu cầu restart session. Package phụ thuộc có thể thay đổi; cùng seed không đảm bảo cùng prediction. Resume còn yêu cầu environment khớp context cũ. (Nguồn: NB37 cell 0,8.)

Thời gian đã ghi là **13.784,854 giây**, khoảng **3 giờ 49 phút 45 giây**, cho NB37 train M và xuất blend. Không bao gồm tạo C68. Giới thiệu notebook cũ nói runtime T4 chưa đo vì được viết trước lần FULL; `run_summary.json` là bằng chứng sau chạy. ⚠️ **KHÔNG TÌM THẤY TRONG REPO** số RAM/VRAM cực đại và chi phí tổng đầy đủ để tạo cả C68+M. Không suy bộ nhớ yêu cầu từ số ZIP hoặc tên accelerator. (Nguồn: `run_summary.json`; reports/40.)

<a id="kaggle"></a>
### 8.3 Chạy FULL trên Kaggle theo hướng dẫn đã có

Quy trình này để **chủ dự án tự thao tác**; lượt tài liệu không truy cập trình duyệt/API/CLI Kaggle.

1. Import NB37; gắn các input ở mục 8.1.
2. Chọn GPU T4x2 theo hướng dẫn notebook. Bật Internet nếu cần cơ chế cài dependency thiếu.
3. Chỉ chỉnh **cell 2**. Giữ `MODE="AUTO"`; wrapper chỉ cho phép FULL trên Kaggle.
4. Để đường dẫn trống cho tự dò. Nếu báo nhiều nguồn, điền chính xác các đường dẫn trong panel Input vào `COMPETITION_PATH` và `C68_PATH`.
5. Giữ recipe, source cells và hashes. Run All. Notebook sẽ kiểm input/source/environment trước khi fit.
6. Đọc `run_summary.json`: hoàn tất là `FULL_COMPLETE_EXPERIMENTAL` và `model_training=COMPLETED_ON_KAGGLE`. Từ “EXPERIMENTAL” không có nghĩa chạy dở; nó nhắc output chưa tự được promote/submit.
7. Giữ recovery packet và đem metrics/output về đúng tên. Chủ dự án tự chọn CSV và tự submit nếu cần; ghi tên file, SHA, public/private để lưu hồ sơ.

Nguồn toàn quy trình: NB37 cell 0,2,8,10; reports/37 handoff. Không có lệnh shell FULL được repo yêu cầu cho người dùng nên tài liệu không tự tạo thêm lệnh push kernel hoặc submit.

### Các biến cần hiểu trước khi đổi

| Biến cell 2 | Mặc định | Khi nào dùng |
|---|---|---|
| MODE | AUTO | Tự chọn FULL trên Kaggle, smoke local; không ép FULL local |
| COMPETITION_PATH | Chuỗi rỗng | Điền nếu phát hiện nhiều thư mục train/test/sample |
| C68_PATH | Chuỗi rỗng | Điền đường dẫn CSV có đúng SHA khi auto-detect nhập nhằng |
| NB37_RESUME_PATH | Chuỗi rỗng | Output/recovery của đúng lần NB37 trước |
| ALLOW_INSTALL_MISSING | True | False khi người chạy đã chuẩn bị package hợp lệ |
| MAX_NEW_UNITS | 60 | Bao phủ lịch 51 main units khi chưa reuse; không là số cây |
| MAX_RUN_HOURS | 8,0 | Guard trước unit kế tiếp, không ngắt một unit đang chạy |

Nguồn: NB37 cell 2,8. Seeds nằm trong source đã pin, không là biến người mới nên chỉnh để “tăng điểm”. Đổi seed/model khiến kết quả là một experiment mới và cache context khác.

<a id="outputs"></a>
### 8.4 File cần lấy về và đọc

Output root FULL: **`/kaggle/working/mldl_blend37/`**. (Nguồn: NB37 cell 8.)

| File | Dùng để làm gì |
|---|---|
| `submission_c68_50_m50.csv` | Nhận diện đúng ứng viên 50/50; điểm private 0,94882 thuộc CSV lần đã nhận, không bảo đảm cho lần retrain mới |
| `submission_c68_75_m25.csv` | Ứng viên tỷ lệ còn lại |
| `submission_mldl_rebuilt.csv` | Endpoint M của đúng lần chạy |
| `submission.csv`, `submission_c68_original.csv` | C68 gốc được giữ nguyên |
| `blend_export_commit.json` | Hash các CSV đã qua kiểm xuất |
| `mldl_oof_with_ids.csv` | OOF M có ID/nhãn/fold, dùng tính lại metric |
| `mldl_training_metrics.json`, `run_summary.json` | Metrics, trạng thái, data/source/environment context |
| `nb37_metrics.zip` | Gói đem về phân tích sau mỗi lượt; nếu lỗi thêm log |
| `results_nb37.zip` và toàn Output | Recovery, giữ lại khi cần resume; caches nằm trong `training/notebook_run/` |

Nguồn: NB37 cell 0,8; reports/37 handoff. Metrics ZIP **không thay** recovery ZIP. Có output `submission.csv` chưa đủ chứng minh các blend đã hoàn tất vì default có thể tồn tại từ lúc chỉ copy C68.

Kiểm CSV phải bao gồm đúng hai cột, đầy đủ và duy nhất ID, tập ID trùng sample, thứ tự sample, số hữu hạn trong `[0,1]`, và tên/SHA đúng vai trò. Chỉ nhìn file có mở được trong bảng tính là chưa đủ. (Nguồn: NB37 `aligned_probs`, `commit_outputs`; AGENTS.md.)

<a id="resume"></a>
### 8.5 Tiếp tục khi PARTIAL

NB37 ghi cache số bằng atomic write và manifest. Một **main unit** là một phần công việc như AUX của một fold, một pillar-fold hoặc full refit; một unit có thể fit nhiều estimator. Lần FULL có **51 main units, 81 caches** gồm **10 AUX +30 GLM-offset +40 base-fold +1 full-refit**. Vì thế đếm 81 file không có nghĩa đã train 81 mô hình độc lập. (Nguồn: reports/40; `nb37_checkpoint.json`.)

Nếu dừng vì budget:

1. Giữ toàn Output hoặc recovery ZIP mới nhất. Loose caches có thể mới hơn ZIP vì ZIP được refresh sau main unit hoàn tất.
2. Lần sau gắn đúng một output NB37 mới nhất, cùng official data/C68, cùng source và environment.
3. Điền `NB37_RESUME_PATH` nếu có nhiều nguồn; Run All cùng notebook.
4. Context/hash/schema khác thì dừng để phân tích. Không sửa manifest cho qua hoặc trộn cache nguồn khác.

Nguồn: NB37 cell 8 `RunState`, `restore`; reports/37 handoff. Cache thiếu manifest bị quarantine, nghĩa là cách ly khỏi phần có thể dùng lại. Gói metrics không có đầy đủ numeric caches để tiếp tục training. Guard tám giờ kiểm trước unit mới, không đảm bảo một session luôn kết thúc đúng giới hạn nếu một unit dài.

<a id="smoke"></a>
### 8.6 Local smoke đã thực hiện trong lượt onboarding này

Lệnh smoke canonical đã có trong repo, chạy từ root:

```powershell
python -X utf8 notebooks/run_smoke.py notebooks/00_GM80_V51_20.ipynb --timeout 300
```

Nguồn lệnh: [reports/64_Best_Version_Reanalysis_20261210.txt](../64_Best_Version_Reanalysis_20261210.txt); runner hiện tại [notebooks/run_smoke.py](../../notebooks/run_smoke.py). `START_HERE.md` nói runner ở root nhưng đường dẫn đó không còn đúng với cây hiện tại. Không thực thi notebook tham chiếu nguyên bản trên local.

**Để chỉ tạo file mới trong `reports/onboarding/`, lượt này chạy bản sao nguyên byte của notebook/runner trong `_audit/smoke_workspace/`.** Các input cần thiết cũng được copy nguyên byte từ `smoke_inputs/`. Runner vẫn tạo process CPU mới, seed 42, giới hạn thread2, timeout300s. Hash các bản sao được kiểm trước chạy. Output nằm dưới thư mục cô lập, không ghi đè `outputs/` cũ. Đây là thay đổi nơi chạy phục vụ audit, không sửa logic notebook.

| Phép kiểm thực chạy | Input thật/mô phỏng | Kết quả và giới hạn |
|---|---|---|
| NB00 | 512 test IDs thật; GM/V5.1 thật, V5.1 bị xáo thứ tự | Exit 0;3 CSV prediction đọc lại hợp lệ; độc lập odds kiểm B, max error1,1102230246251565e-16; không training |
| NB37 SMOKE | 512 C68 IDs thật; M prediction fixture **tổng hợp**, seed 42 | Exit 0;5 CSV prediction đọc lại hợp lệ; `SMOKE_BLEND_ORCHESTRATION_ONLY`; `model_training=NOT_RUN` |
| Official data readback | Đọc đầy đủ CSV gốc, không fit | Schema/row/label/missing/ID/hash được lưu trong data_profile |
| Champion CSV và M OOF readback | Output FULL đã có | Kiểm công thức/ID/hash và tính lại M AUC; không train lại |

Nguồn mới: [_audit/smoke_nb00_verification.json](_audit/smoke_nb00_verification.json), [_audit/smoke_nb37_verification.json](_audit/smoke_nb37_verification.json), [_audit/data_profile.json](_audit/data_profile.json), [_audit/verification.json](_audit/verification.json). Thời gian và exact command của process nằm trong từng JSON/log; nhật ký tổng hợp ở [phụ lục](13_appendix.md#verification).

Không có fixture nhãn giả mới để chứng minh chất lượng. NB37 smoke không chạy GLM/XGB/AUX/RealMLP/EBM/GPU, không cài package, không đo ROC-AUC mô hình. Lượt này không chạy FULL, không submit và không cần tài khoản Kaggle. Default `python` trong máy không có stack NumPy/pandas; audit dùng bundled Python có sẵn NumPy2.3.5/pandas3.0.1, nên kết quả kiểm công thức không đồng nghĩa môi trường training đã sẵn sàng. (Nguồn: lệnh probe và smoke command logs của lượt này; mô hình dùng đúng trạng thái NOT_RUN.)

<a id="errors"></a>
### 8.7 Lỗi thường gặp và xử lý theo contract

| Hiện tượng | Ý nghĩa | Xử lý phù hợp |
|---|---|---|
| Không tìm thấy C68 / sai hash | CSV khác endpoint, bị lưu lại khác byte, hoặc gắn nhầm C61 | Lấy lại exact C68; không thay hằng SHA để nhận file khác |
| Nhiều competition folders/C68/resume outputs | Auto-detect không chọn được duy nhất | Điền đường dẫn explicit trong cell2, giữ đúng input |
| CUDA không khả dụng | FULL chưa có GPU theo contract | Chọn accelerator đã hướng dẫn trước khi fit |
| Package thấp hơn minimum | Source không bảo đảm API tương thích | Dùng cơ chế preflight/cài thiếu của notebook trên Kaggle; nếu package đã import thay đổi, restart |
| Resume environment/context mismatch | Dữ liệu, code, GPU/package hoặc ordered IDs không khớp | Giữ cache, tìm đúng bối cảnh; không vá manifest |
| Budget stop/PARTIAL | Chưa đủ units hoặc chưa đủ export | Giữ recovery, tiếp tục theo mục8.5; không coi default C68 là blend hoàn tất |
| OOF/dispersion assertion fail | Source quality/consistency guard chưa đạt | Đem log về; không hạ ngưỡng để buộc xuất CSV |
| Điểm0,94862 gắn vào M_rebuilt | Nhầm điểm CSV lịch sử với retrain | Dẫn điểm lịch sử riêng; điểm file mới chỉ có sau đo đúng file |
| Không có candidate sau một screen | Có thể là gate fail đúng thiết kế | Đọc summary/decision, không mặc định lỗi; NB39–43 đều có ví dụ |
| Nhầm `nb37_metrics.zip` và `results_nb37.zip` | Metrics thiếu cache training | Dùng recovery ZIP/full Output để resume, metrics để phân tích |

Nguồn: NB37 cell8; reports/37,40,47,53,58,63. Bảng không yêu cầu thử lại các giả thuyết đã bị loại.

<a id="history"></a>
### 8.8 Nếu cần nghiên cứu nhánh lịch sử

Không chạy toàn bộ notebook để “được bản cuối”. Dùng chuỗi input đúng mục tiêu:

| Mục tiêu lịch sử | Quan hệ input đã ghi | Giới hạn |
|---|---|---|
| Dựng B | NB00 + sample + A +V5.1 full-refit | Chỉ phối test; không có B OOF |
| Hiểu NB11–15 | V7.2/GM cache →NB11 →NB12/NB13, rồi NB15 tổng hợp | Cần artifact cùng ID/fold, không chỉ các CSV test |
| Hiểu public NB24 | NB19 đầy đủ →NB24; NB25 còn cần output24; NB26 cần output25 | Không cần NB20/21/23 làm parent24; dữ liệu source upstream có giới hạn tái lập |
| Tiếp tục NB36 | Input C61 + competition, optional known NB35 cache | Chưa có FULL; không gọi replica smoke là thử bốn replica thật |
| Kiểm toàn recipe NB37 | NB44 có source C68/M nhúng + input reference/resume phù hợp | Partial hiện tại chưa có blend metric; không được tự xem là hoàn tất |

Nguồn: từng notebook cell0; reports/24,25,26,36 handoff,68. ⚠️ **KHÔNG TÌM THẤY TRONG REPO** một lệnh duy nhất đã kiểm có thể tái tạo nguyên byte tất cả mốc từ raw data. Có thể tái chạy recipe theo notebook, nhưng phải ghi lại đúng phiên bản và phân biệt bản tái tạo với output đã đo.
