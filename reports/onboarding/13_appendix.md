# Phụ lục và nhật ký kiểm chứng

[Về tổng quan](PROJECT_OVERVIEW.md) · [Giải phẫu champion](02_models.md) · [Cách chạy](04_howto_run.md)

Mục lục: [13. Danh mục nguồn](#s13) · [Cây thư mục](#tree) · [Nhận diện CSV](#hashes) · [OOF từng fold](#folds) · [Nhật ký kiểm chứng](#verification).

<a id="s13"></a>
## 13. Danh mục nguồn cần mở khi tiếp quản

| Nhóm | File hoặc thư mục | Dùng để kiểm điều gì |
|---|---|---|
| Quy tắc | [AGENTS.md](../../AGENTS.md), [START_HERE.md](../../START_HERE.md) | Mốc A/B, giới hạn local/Kaggle và cách nhận output |
| Champion notebook | [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb) | Source nhúng, input, công thức, cache và export |
| Kết quả chính | [reports/40_NB37_FULL_Results_20261208.txt](../40_NB37_FULL_Results_20261208.txt) | Điểm do người dùng báo, audit lần FULL và giới hạn |
| Phân tích mới | [reports/64_Best_Version_Reanalysis_20261210.txt](../64_Best_Version_Reanalysis_20261210.txt), [reports/69_NB37_Architecture_and_Results_20261211.md](../69_NB37_Architecture_and_Results_20261211.md) | Đối chiếu private/public và kiến trúc thực tế |
| C68 | [Source notebook](../../outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb), [source text](../../outputs/champion94868_drive_audit_20261207/improved_source.txt) | Tám pillar, folds/seeds, refit và meta |
| Đối chiếu C68/M | [reports/38_Champion94868_MLDL62_Blend_Assessment_20261207.txt](../38_Champion94868_MLDL62_Blend_Assessment_20261207.txt) | Lineage, điểm lịch sử, lý do thử hai tỷ lệ |
| Source M | [mldl_source.txt](../../outputs/mldl_champion_comparison_20261207/mldl_source.txt), [bản trích source nhúng](./_audit/nb37_original_cells.txt) | Helper/model/meta/full-refit nguyên văn |
| Output NB37 | [received_20261208](../../outputs/37_mldl_blend/received_20261208) | Năm CSV, OOF và JSON gốc đã nhận |
| Điểm đúng file | [best_measured_reference.json](../../outputs/37_mldl_blend/received_20261208/best_measured_reference.json) | File 50/50/SHA/nguồn private 0,94882 |
| Training context | [run_summary.json](../../outputs/37_mldl_blend/received_20261208/run_summary.json) | Dữ liệu, packages/GPU, runtime, trạng thái và M OOF |
| Model metrics | [mldl_training_metrics.json](../../outputs/37_mldl_blend/received_20261208/mldl_training_metrics.json) | Pillar/meta/LOFO và refit audit |
| OOF M | [mldl_oof_with_ids.csv](../../outputs/37_mldl_blend/received_20261208/mldl_oof_with_ids.csv) | Từng dòng id/nhãn/fold/prediction, không là blendOOF |
| ZIP FULL | [results_nb37.zip](../../outputs_kaggle/results_nb37.zip), [nb37_metrics.zip](../../outputs_kaggle/nb37_metrics.zip) | Gói recovery đầy đủ và gói metrics; không thực thi code nhận từ ZIP |
| Mốc public | [reports/24_Results_and_25_ContextRisk_Handoff.md](../24_Results_and_25_ContextRisk_Handoff.md), [NB24 CSV](../../outputs/24_local_risk/full_results_20261130/submission_nb24_public_095239.csv) | Mốc0,95239 giữ riêng |
| Lịch sử | [experiment_log.md](../experiment_log.md), [experiment_history.md](../experiment_history.md) | Giả thuyết, kết quả theo thời điểm; cần đối chiếu source mới |
| Validation toàn recipe | [NB44](../../notebooks/44_NB37_Fixed_Champion_Outer_Validation.ipynb), [reports/68…](../68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt) | Trạng thái partial; chưa có paired blend metric |
| References gốc | [Grandmaster](../../references/S6E11_Grandmaster.ipynb), [V5.1](../../references/V5_01_Full_Refit.ipynb) | Nguồn hai endpoint ban đầu, không chạy FULL local |

<a id="tree"></a>
### 13.1 Cây thư mục hai–ba cấp

Cây đầy đủ trước khi tạo bộ onboarding được lưu ở [_audit/tree_before.txt](_audit/tree_before.txt), gồm toàn bộ tên file/thư mục đến ba cấp của phần project được khảo sát. Không liệt kê nội bộ `.git`, thư mục cấu hình agent, `__pycache__` và cây package `local_deps`/`stable_deps`. Chúng không là nguồn mô hình cần người mới mở. `reports/onboarding/` chưa tồn tại tại thời điểm snapshot nên không xuất hiện trong cây đó.

```text
Antigravity_S6E11/
  AGENTS.md
  START_HERE.md
  data/                 train.csv, test.csv, sample_submission.csv
  kaggle_inputs/        gm_test.csv, v51_refit_test.csv
  references/           Grandmaster, V5.1 notebooks
  version/              Submit_V4/, Submit_V5/, Submit_V6/, Submit_V7/
  GLM/                  source và ZIP Champion Layer-2/EDA
  notebooks/            toàn bộ notebook theo timeline, run_smoke.py
  outputs/              build/audit/smoke/received/full_results theo từng nhánh
  outputs_kaggle/       ZIP kết quả người dùng đưa về
  reports/              log, kết quả, handoff theo thời điểm
  smoke_inputs/         mẫu thật và fixtures có manifest
  reports/onboarding/   bộ tài liệu mới và _audit/
```

Đây là bản đồ đọc nhanh; tên đầy đủ đến ba cấp nằm trong cây liên kết ở trên. `runs/` và runner ở root không có trong snapshot hiện tại. Sự vắng mặt được kiểm bằng inventory, không suy từ hướng dẫn cũ.

### Phương pháp đọc nguồn

Lượt này đọc và lưu nguyên source của mọi cell trong 44 notebook ở `notebooks/`, hai reference và 90 báo cáo Markdown/text trực tiếp trong `reports/`. Static survey parse toàn bộ code cell và các chuỗi source Python nhúng, nhận diện phần trùng để tránh coi framework lặp lại là ý tưởng mới. Phần logic liên quan từng thí nghiệm, kết quả/gate và toàn bộ cell NB37 được đối chiếu riêng; không chạy các notebook training chỉ để xem nội dung. Source C68 ngoài hai thư mục này được đọc để truy lineage. Nguồn: [_audit/notebooks_inventory.json](_audit/notebooks_inventory.json), [_audit/reports_inventory.json](_audit/reports_inventory.json), [_audit/all_code_survey.json](_audit/all_code_survey.json).

Static survey không chứng minh mọi nhánh runtime hoặc mọi dependency hoạt động. Những kiểm thực chạy được phân biệt bên dưới. Các báo cáo hội nghị đang được chỉnh song song không là nguồn quyết định điểm/kiến trúc trong tài liệu onboarding.

### Đọc ZIP Final95.237

ZIP gốc được kiểm CRC và giải nén vào thư mục tạm trong `_audit/tmp_final_results/`, không sửa original. Các README/reports, source và JSON trong gói được đọc để phân biệt Primary, Experimental và nhánh nghiên cứu lịch sử. ZIP thiếu upstream/validation vectors cần thiết để tự tái tạo nguyên byte toàn pipeline; đọc báo cáo18 cho giới hạn đó. Nguồn inventory: [_audit/final_zip_inventory.json](_audit/final_zip_inventory.json).

ZIP có **96 members**, SHA-256 `e8f935cd43e6f63f031d26a281979ae63d02a34867938d131199d08b8d4c6192`; tổng bytes giải nén theo directory là **32,960,752**. Hai CSV cuối đã được đọc lại trong lượt này. Không thực thi scripts lấy từ ZIP.

<a id="hashes"></a>
### 13.2 Nhận diện CSV bằng SHA-256

Các hash dưới đây đã tính lại từ byte thật trong lượt onboarding; nguồn là các file ở cột đường dẫn và [_audit/verification.json](_audit/verification.json).

| Vai trò | File trong repo | SHA-256 |
|---|---|---|
| A | `kaggle_inputs/gm_test.csv` | `de75abde42048336046c2400f320ff4deaab00f4194985479f919da2375e9a22` |
| V51 | `kaggle_inputs/v51_refit_test.csv` | `10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816` |
| C68 | `outputs/37_mldl_blend/received_20261208/submission_c68_original.csv` | `8dc97054271df775f4b0ea266934ef8f75de319aac8b348c2956610cfa2e60bb` |
| M | `outputs/37_mldl_blend/received_20261208/submission_mldl_rebuilt.csv` | `dfc7168c1b18f95121ba93772e57aa72f9f0b1ee17d3f6cd71c0118a4ea0bf75` |
| 75 | `outputs/37_mldl_blend/received_20261208/submission_c68_75_m25.csv` | `d1d00d85b6b4e592b07e500b306c10c1131baa3fbcc202addbb5ddfa4500189d` |
| 50 | `outputs/37_mldl_blend/received_20261208/submission_c68_50_m50.csv` | `fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0` |
| default | `outputs/37_mldl_blend/received_20261208/submission.csv` | `8dc97054271df775f4b0ea266934ef8f75de319aac8b348c2956610cfa2e60bb` |
| NB24 | `outputs/24_local_risk/full_results_20261130/submission_nb24_public_095239.csv` | `aa8c00df509ac0d7cc64886e61bbfc61443899a3e98aa2bd4bd1ec99f5e8d709` |
| Primary | `reports/onboarding/_audit/tmp_final_results/research_s6e11_chatgpt_breakthrough/candidates/final/S6E11_ChatGPT_Primary_AtomicV2_LGB.csv` | `a486472a268a7cf9a07557b9591abd8e68224d4115655f65d0a5a1cf9dae3bcc` |
| Experimental | `reports/onboarding/_audit/tmp_final_results/research_s6e11_chatgpt_breakthrough/candidates/final/S6E11_ChatGPT_Experimental_AtomicV2_TripleSmooth.csv` | `ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe` |

`default` và `C68` trùng byte; không là output mới đạt 0,94882. Hash chứng minh nhận diện bytes, không tự chứng minh điểm hay model không leakage. Mốc B là công thức từ A và V51; không tự gán một vector OOF của nhánh khác cho B.

<a id="folds"></a>
### 13.3 M OOF theo từng fold, tính lại mới

Mỗi dòng dưới đây thuộc OOF legacy metaCV của **M_rebuilt**, không thuộc blend C68/M. Nguồn: `outputs/37_mldl_blend/received_20261208/mldl_oof_with_ids.csv`; tính lại bằng average-rank/Mann–Whitney trong `_audit/verify_facts.py`. Fold assignment SKF10/seed 2026 cũng được tái dựng độc lập bằng NumPy và so từng dòng.

| Fold | AUC tính lại |
|---|---:|
| 0 | 0.9525341013 |
| 1 | 0.9511014729 |
| 2 | 0.9513562991 |
| 3 | 0.9507860816 |
| 4 | 0.9553989539 |
| 5 | 0.9525128046 |
| 6 | 0.9530186165 |
| 7 | 0.9470568296 |
| 8 | 0.9527470488 |
| 9 | 0.9513475742 |
| Pooled | **0.9517736692001** |
| Mean fold | 0.9517859782467 |

Logloss gộp tính lại **0.0438000824155**; **699,960** OOF IDs, **11,689** positives. Sai khác với artifact ở mức dung sai 1e-12. Không có phép tính AUC test/private mới.

<a id="verification"></a>
## Nhật ký kiểm chứng

### Phạm vi và các lần chạy thật

| Công việc | Bằng chứng mới | Kết quả thực tế |
|---|---|---|
| Khảo sát source/tree | collect_sources.py; survey_code.py; inventories | Đọc 46 notebook trong notebooks/references,244 code cells; không fit |
| Đọc data đầy đủ | data_and_smoke.py; data_profile.json | Đọc row/schema/label/missing/ID/hash; không fit |
| Smoke NB00 trên bản sao nguyên byte | smoke_nb00_stdout.txt; smoke_nb00_verification.json | Exit 0;512 ID thật;3 prediction CSV hợp lệ; không fit |
| Smoke NB37 trên bản sao nguyên byte | smoke_nb37_stdout.txt; smoke_nb37_verification.json | Exit 0;512 C68 ID thật, M tổng hợp;5 prediction CSV hợp lệ; training NOT_RUN |
| Kiểm lại số và output | verify_facts.py; verification.json | 94 checks PASS;0 model/optimizer fits; nguồn gốc được giữ đúng scope |

Thời gian mới đo: NB00 **3,477 giây**, NB37 smoke **5,266 giây**, verifier lần cuối **3,311 giây**. Đây là thời gian local của kiểm kỹ thuật, không là runtime retrain FULL. Exact executable, command, cwd và input-copy hashes nằm trong từng receipt JSON. Các lệnh thực chạy của lượt này đi qua các script mới trong `_audit/`; các script chỉ ghi bên trong `reports/onboarding/`.

NB00 kiểm công thức B độc lập bằng odds có max error **1.1102230246251565e-16**. Hai blend FULL NB37 từ endpoint CSV được kiểm độc lập bằng odds có max error **2.2204460492503131e-16**. Tất cả10 CSV được verifier đọc lại có299.984 ID duy nhất, đúng thứ tự,hai cột đúng và probability hữu hạn trong[0,1]. Nguồn từng kiểm nằm trong `verification.json.checks`.

### Mẫu kiểm tra chéo ngẫu nhiên sau khi viết

Chọn ngẫu nhiên tái lập được **18** khẳng định từ danh sách factchecks bằng seed **20261211**, nhiều hơn yêu cầu 15. Các khẳng định này có trong nội dung tài liệu và được mở lại source/CSV/JSON tương ứng; không dựa vào câu chữ trong chính báo cáo để tự xác nhận.

| # | Khẳng định được chọn | Nguồn đối chiếu | Kết quả |
|---|---|---|---|
| 1 | M test phối CV/full-refit 50/50 | `NB37 ORIGINAL_CELLS[19]` | PASS |
| 2 | 24 predictors gồm 13 số, 5 category, 6 boolean | `NB37 cell 6 -> ORIGINAL_CELLS[4]; data/train.csv` | PASS |
| 3 | Train có 26 cột | `data/train.csv` | PASS |
| 4 | F02e dùng bốn lá | `NB37 ORIGINAL_CELLS[9]` | PASS |
| 5 | M_rebuilt chưa có điểm private riêng trong run artifact | `run_summary.json` | PASS |
| 6 | EBM dùng 1.024 bins và 30 interactions | `NB37 ORIGINAL_CELLS[3,15]` | PASS |
| 7 | Wrapper runtime thực nhận 13.784,854 giây | `run_summary.json` | PASS |
| 8 | CORE4 không thêm F01e làm cột thứ năm | `NB37 ORIGINAL_CELLS[17]` | PASS |
| 9 | C68 dùng 5 folds, encoder seeds 42/137 | `outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb` | PASS |
| 10 | M dùng 10 folds và seed 2026 | `NB37 cell 6 -> ORIGINAL_CELLS[3,4]` | PASS |
| 11 | Số vòng F02e trung bình 348,2 | `mldl_training_metrics.json` | PASS |
| 12 | NB37 FULL đã nhận hoàn tất 51 main units | `run_summary.json` | PASS |
| 13 | C68 phối 70% refit với 30% fold-average | `outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb` | PASS |
| 14 | M pooled metaOOF AUC 0,9517736692 | `mldl_oof_with_ids.csv` | PASS |
| 15 | RealMLP dùng 3 epochs và n_ens 16 | `NB37 ORIGINAL_CELLS[3,13]` | PASS |
| 16 | Weight F02e in 0 không loại prediction nền khỏi công thức | `NB37 ORIGINAL_CELLS[17]; mldl_training_metrics.json` | PASS |
| 17 | Không có missing values theo phép đọc train/test | `data/train.csv; data/test.csv` | PASS |
| 18 | Sample có 299.984 test IDs | `data/sample_submission.csv` | PASS |

Các private/public score không được “tính lại” từ test thiếu nhãn. Chúng được đối chiếu với báo cáo điểm người dùng đã lưu, exact filename và SHA; nguồn chính là reports/40 và reports/64 và best_measured_reference.json. Mục kết quả luôn ghi rõ mức bằng chứng này.

### File gốc và hoạt động song song

Đã so metadata của **5,238** file có trước và tính lại hash **139** source notebook/reference/báo cáo/quy tắc trong phạm vi kiểm. Notebook, references, báo cáo gốc trực tiếp và các CSV/ZIP được dùng làm nguồn không bị lượt này ghi lại.

Có thay đổi song song trong `reports/fjcai_paper/` so với snapshot ban đầu; verifier lần đầu dừng ở điều kiện bất biến toàn workspace. Các tool/script của lượt onboarding không ghi vào thư mục đó. Sau khi kiểm vị trí thay đổi, verifier giữ danh sách `concurrent_external_changes`, kiểm bất biến phần nguồn còn lại và không gọi toàn workspace là bất biến. Không phục hồi hoặc ghi đè các thay đổi song song. Danh sách paths thực tế nằm trong verification.json.

### Những phần chưa chạy/chưa thể xác nhận

- FULL training M/C68, real GPU resume và tính ổn định giữa nhiều lần retrain: **NOT_RUN** trong lượt này.
- Base learners M ở smoke NB37: **NOT_RUN**; fixture M tổng hợp chỉ thử blend/export/source guard.
- AUC của test/private và ý nghĩa thống kê của gain private: không có test labels để tính.
- Matched OOF của cả C68/M và validation trực tiếp recipe production CV/refit: chưa có kết quả hoàn tất.
- UI viewer/render Mermaid, thao tác Kaggle, kernel push hoặc submit: **NOT_RUN**.

### Tự rà chất lượng tài liệu

Đã đọc lại phần nhận diện champion, các tầng tỷ lệ, data dictionary, mỗi dòng timeline và phần khuyến cáo validation để đối chiếu sources. Liên kết file/anchor, đủ44 notebook trong timeline, đủ20 câu hỏi, đủ18 mẫu kiểm và đủ các mục0–13 được kiểm bằng script `verify_documents.py`; kết quả máy đọc ở [_audit/document_checks.json](_audit/document_checks.json).

Tất cả nội dung mới của lượt này nằm trong `reports/onboarding/`. Bằng chứng mới cần đọc đầu tiên là `verification.json`, hai receipt smoke và `document_checks.json`; các source dumps/ZIP tạm chỉ phục vụ truy nguồn sâu.
