# Bản đồ phiên bản V1 → V3 → V5.1 — Bước 1

Ngày chốt bản đồ: 13/12/2026. Trạng thái: **dừng tại Bước 1 để người đọc xem phạm vi** theo
`C:/Users/ADMIN/Downloads/Prompt_Codex_V1_to_V51_Explained.md`, mục Quy trình/Bước 1.
Chưa viết bộ giải thích ở các bước sau.

Mục lục: [Quy ước](#quy-uoc) · [Luồng chuẩn](#luong-chuan) · [Tiền thân và thử nghiệm V3](#tien-than) ·
[V4–V7](#v4-v7) · [Các notebook ngoài luồng](#ngoai-luong) · [Nguồn GLM/C68/M](#nguon-khac) ·
[Mâu thuẫn và khoảng trống](#khoang-trong) · [Điểm dừng](#diem-dung).

<a id="quy-uoc"></a>
## 1. Quy ước và phạm vi đã rà

**[Sự thật từ repo]** Xương sống là **Frozen V1 → V3 research → V5.1 full refit**.
Tên phát hành **V2 là bí danh của V3**, không tạo một mô hình trung gian độc lập.
Nguồn: [luồng chuẩn đã xác minh](../V1_V3_V51_Canonical_Flow_20261213.md), §§1–7;
[README phát hành V2](../../outputs/v3_to_v51_lineage_20261213/sources/V3_README_archived_as_V2_original.md), §1.

**[Sự thật từ repo]** Kiểm kê hiện tại có **46** file notebook trong `notebooks/`, **15** trong
`version/`, **2** trong `references/` và **2** trong `GLM/`; tổng **65** file trong các thư mục đó.
Hai notebook nguồn Frozen V1/V3 còn được lưu ở thư mục truy nguồn riêng. File trùng mã hoặc bản
resume không được tính thành một mô hình mới. Nguồn: [_evidence/source_inventory.json](_evidence/source_inventory.json),
`notebook_counts` và `notebooks`; [kiểm chứng nguồn gốc](../../outputs/v3_to_v51_lineage_20261213/lineage_audit.json),
`copied_source_files`. Kiểm kê này đọc cấu trúc/source notebook, không có nghĩa đã đọc sâu mọi
cell hay chạy mọi pipeline; đọc sâu từng bản thuộc Bước 2.

**[Kiến thức nền]** CV là đánh giá qua các phần chia của train; OOF là prediction của các dòng
được giữ ngoài mô hình nền. Public/private LB là điểm trên các phần test do Kaggle giữ nhãn.
Partial OOF chỉ bao phủ phần đã hoàn tất. Các metric khác scope/fold không được dùng như một
phép so sánh cặp trực tiếp.

**[Sự thật từ repo]** Quy ước cell trong tài liệu này là **index JSON từ 0**; có notebook nhúng
source notebook khác nên cần phân biệt cell ngoài với `ORIGINAL_CELLS` bên trong. Nguồn:
[_evidence/source_inventory.json](_evidence/source_inventory.json), `cell_convention`;
[NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), cell 6.

**[Sự thật từ repo]** Trong cột đường chạy, **K** nghĩa là import notebook được chỉ ra, gắn các
input trong dòng đó, chọn FULL/AUTO theo cell cấu hình và Run All trên Kaggle. Đây là mô tả,
không phải thao tác đã thực hiện. Source reference chỉ được đọc. Prompt hiện tại giới hạn mọi
file mới ở thư mục tài liệu này và cấm sửa file cũ; vì vậy lượt này không cập nhật experiment_log,
không chạy smoke gây ghi đè output cũ và không train. Nguồn: prompt người dùng, Quy tắc 5;
[AGENTS.md](../../AGENTS.md), mục Cách làm/bước 3,7.

Trong các bảng, `không áp dụng` nghĩa là công cụ audit/recovery không có metric mô hình mới.
`⚠️ KHÔNG TÌM THẤY` nghĩa là không có bằng chứng phù hợp trong các nguồn đã chỉ ra; không đồng
nghĩa chưa từng chạy. Số LB là số được hồ sơ ghi lại, không phải kết quả truy vấn Kaggle mới.

<a id="luong-chuan"></a>
## 2. Ba mốc trên luồng chuẩn và các bí danh

**[Sự thật từ repo]** Sơ đồ dưới phân biệt phát triển phương pháp với input tính toán.
Nguồn: [luồng chuẩn](../V1_V3_V51_Canonical_Flow_20261213.md), §§2–7;
[V3 gốc](../../outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb),
cells 2,17,21; [V5.1](../../references/V5_01_Full_Refit.ipynb), cells 5,12,15.

```mermaid
flowchart TD
    V1["Frozen V1"] -. "Phương pháp nền và đối chứng nghiên cứu" .-> V3["V3 research = nhãn release V2"]
    E["Các thí nghiệm E0–E7"] -. "Kinh nghiệm feature/mô hình" .-> V3
    DATA["CSV cuộc thi"] --> V3
    V3 --> BANK["Bank OOF/test, GLM margins, manifest"]
    BANK --> V51["V5.1 full refit"]
    DATA --> V51
    V51 --> SUB["submission_v5_full_refit.csv"]
    V3 --> V4["Nhánh thử V4"]
    V3 --> V5X["Các thử nghiệm V5 khác"]
```

| Mốc/địa vị | Notebook/script gốc | Input và bản trước | Output; đường chạy | CV/OOF được ghi | LB được ghi và nguồn |
|---|---|---|---|---|---|
| **V1 — luồng chuẩn** | [V1_Frozen_original.ipynb](../../outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb) | CSV cuộc thi; không cần một model pretrained trước đó | `submission_V1.csv` gốc được archive thành `final_release/V1/submission.csv`; K với config/data đúng | 5-fold seed42; OOF **0,9508988577291527** (nguồn: [README V1](../../outputs/v3_to_v51_lineage_20261213/sources/V1_README_original.md), §§1–3) | Public **0,95069**; private ⚠️ KHÔNG TÌM THẤY trong nguồn này (cùng README §2) |
| **V3 research — luồng chuẩn** | [V3 gốc](../../outputs/v3_to_v51_lineage_20261213/sources/V3_Research_archived_as_V2_original.ipynb); scripts trong `Downloads/research_v3.zip::research_v3/scripts/` | CSV; kế thừa phương pháp/đối chứng V1; bank V3 tùy chọn để replay. V1 predictions chỉ dành chẩn đoán tùy chọn (nguồn: notebook cells 2,17,21) | `research_v3/submission_v3.csv`, `submission.csv`; K, cache off để train từ raw. Bank đã có trong `research_v3.zip` (nguồn: notebook cells 7,21; manifest gốc) | 5-fold seed42; OOF legacy **0,9510770826396684** (nguồn: [manifest V3](../../outputs/v3_to_v51_lineage_20261213/sources/v3_manifest_original.json), `final_oof_auc`; notebook cell17). Không gọi đây là validation toàn pipeline độc lập | Public **0,95092**; private ⚠️ KHÔNG TÌM THẤY (nguồn: [README V3/release V2](../../outputs/v3_to_v51_lineage_20261213/sources/V3_README_archived_as_V2_original.md), §2) |
| **V2 trong release — bí danh** | `S6E11_Three_Submitted_Solutions_Archive.zip::final_release/V2/notebook.ipynb` | Chính V3 research, không có một lần học V2 riêng | `final_release/V2/submission.csv` giống byte CSV V3; cùng SHA `2cfae2ca…c197bf` (nguồn: [lineage audit](../../outputs/v3_to_v51_lineage_20261213/lineage_audit.json), `naming`, `V3_original_vs_V51_companion_test_only`) | Kế thừa dòng V3, không đếm thêm một kết quả | Cùng điểm V3, không coi là lần tăng mới (nguồn: README V3/release V2 §1–2) |
| **V5 / loạt V5 — tên họ** | Các file `version/Submit_V5/Notebooks/V5_*.ipynb` | Phần lớn dùng bank V3; không phải chuỗi chạy tuần tự từng file | Các output riêng theo TASK; không tìm thấy một predictor độc lập chỉ tên `V5` | Phân biệt refit và các screen V3 (nguồn: [V5.1](../../references/V5_01_Full_Refit.ipynb), cells 3,14,15) | Không gán điểm chung cho cả họ; xem từng nhánh |
| **V5.1 — đích luồng chuẩn** | [references/V5_01_Full_Refit.ipynb](../../references/V5_01_Full_Refit.ipynb); [bản trong version](../../version/Submit_V5/Notebooks/V5_01_Full_Refit.ipynb) giống byte | CSV + `research_v3.zip` hoặc thư mục manifest; đọc OOF/test/margins V3. Không cần checkpoint V4/GM (nguồn: cells 5,12,15) | `/kaggle/working/s6e11_v5/full/refit/submission_v5_full_refit.csv`; K, TASK refit; metadata `refit.json`, `rounds_5fold.csv`, `rounds_full.json` (nguồn: cell12; `version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/`) | Full refit **699.960** train; seed **7/42/101/777/2026**; **không có OOF riêng xác nhận policy full refit** (nguồn: ZIP `refit.json`; cells 3,12) | Public **0,95123** (nguồn: [lịch sử](../experiment_history.md), hàng V5.1; [báo cáo V5.1](../V51_Model_Analysis_20261212.md), bảng kết quả). Số **0,94843** trong ảnh chưa có tiêu đề cột để tự gán private (cùng báo cáo) |

**[Sự thật từ repo]** Đường chạy hiện có: CSV + bank V3 gốc → V5.1 → submission full refit.
Đường raw scratch: train V3 → **xuất bank/manifest tường minh** → V5.1. Notebook V3 phát hành
gốc không tự xuất trọn bộ bank/manifest khi train scratch; không hứa chạy nguyên hai notebook
liền nhau sẽ đủ input. Nguồn: [luồng chuẩn](../V1_V3_V51_Canonical_Flow_20261213.md), §7;
[lineage audit](../../outputs/v3_to_v51_lineage_20261213/lineage_audit.json), `dependency_findings`.

<a id="tien-than"></a>
## 3. Các mốc nghiên cứu trước khi khóa V3

Toàn bộ phần này là **[Sự thật từ repo]** theo hồ sơ nghiên cứu gốc, không phải gain được đo lại
trong lượt này. Không ép mọi thử nghiệm thành một tầng inference của bản cuối.

| Mốc | Nguồn gốc/parent | Input → output; đường chạy | CV/LB và trạng thái có bằng chứng |
|---|---|---|---|
| E0–E2 | Legacy trước V3; không đủ source độc lập trong workspace | ⚠️ KHÔNG TÌM THẤY notebook/output gốc theo từng mã; cần `archive/legacy_experiments/` từ dự án cũ | Audit chỉ ghi phạm vi E0–E7; không gán metric từng mã (nguồn: [V3_REFERENCE_AUDIT_original.md](../../outputs/v3_to_v51_lineage_20261213/sources/V3_REFERENCE_AUDIT_original.md), mở đầu và §2) |
| E3.2/E4.3/E5.1e | Thử group-relative, bin frequency rồi kết hợp feature nền | CSV + feature V1 → các prediction đối chứng; script gốc cụ thể ⚠️ KHÔNG TÌM THẤY trong workspace | Hồ sơ ghi E5.1e LGB **0,9505115** vs V1 LGB **0,9504212**; đây là ghi nhận của audit (nguồn: cùng audit §2). Không có LB riêng được xác nhận |
| E6 | Mở rộng feature trên E5.1e | Thêm nhóm TE/tương tác → các screen | Audit ghi các biến thể giảm điểm, không đi nguyên bộ vào V3; không tự gán một CSV cuối (nguồn: cùng audit §2) |
| E7 GLM / E7 LGB | Các nhánh mô hình bổ sung từ nền cũ | Feature/spline/TE và seed bagging → OOF; paths legacy trong audit | Ghi **0,9505050** cho GLM, **0,9506499** cho LGB; blend nghiên cứu **0,9509399** (nguồn: cùng audit §2). Không phải OOF V3 cuối |
| V3 Track A | `research_v3.zip::research_v3/scripts/exp_a_glm.py`, `research_v3/scripts/exp_a4_b6.py` | Thử A1/A2/A3/A4; chọn A3/A4 và tạo clean margins | A3 **0,9505778**, A4 **0,9506289**; A2 giàu feature không được giữ (nguồn: [V3_RESEARCH_STATE_original.md](../../outputs/v3_to_v51_lineage_20261213/sources/V3_RESEARCH_STATE_original.md), Completed V3 Experiments/Track A) |
| V3 Track B | `research_v3.zip::research_v3/scripts/exp_b_lgb.py` | Thử cấu hình và feature LGB; giữ B2/B3/B5/B6 | B2 **0,9506693**, B6 **0,9508124**; B0/B1/B4 không nằm trong manifest cuối (nguồn: cùng RESEARCH_STATE/Track B; manifest `members`) |
| V3 Track C/D | `research_v3.zip::research_v3/scripts/exp_c_xgb.py`, `exp_d_cat_ebm.py` | Giữ C0/C2/D1/D2; không giữ C1/D3 | C2 **0,9508547**; nhánh bị loại không tự coi không học được tín hiệu (nguồn: RESEARCH_STATE/Track C,D; manifest `members`) |
| V3 Track E | `research_v3.zip::research_v3/scripts/exp_e_ensemble.py` | Bank các ứng viên → chọn thành viên/phương pháp và khóa ensemble | Kết quả V3 ở §2; lựa chọn dùng OOF lịch sử, có giới hạn selection (nguồn: [FINAL_RESEARCH_REPORT gốc](../../outputs/v3_to_v51_lineage_20261213/sources/V3_FINAL_RESEARCH_REPORT_original.md); V3 notebook cell17) |

<a id="v4-v7"></a>
## 4. Họ V4–V7: nhánh nào thật sự đi vào V5.1?

Toàn bộ bảng là **[Sự thật từ repo]**. Mặc định K; input chung của các screen V4/V5 là CSV và
bank V3, output mỗi TASK giữ riêng. Các screen không tự tích lũy thành một pipeline lớn hơn.
Các screen dùng split42, **5 folds**, seed mô hình **7/42/101/777/2026**; các cổng confirm
chuyển sang split137 khi đủ điều kiện. Đây là protocol khai báo, không chứng nhận mọi branch
đã có kết quả. Nguồn: các notebook V4 cells1,3; các notebook V5 cell0 và config TASK/SPLIT;
[V5.1](../../references/V5_01_Full_Refit.ipynb), cells3,5.

| Nhánh; parent | Source và input đặc biệt | Output/đường chạy | CV/metric được ghi; LB; quyết định |
|---|---|---|---|
| V4.1 ← V3 | [V4_1_Lead2_Ablation.ipynb](../../version/Submit_V4/notebooks/V4_1_Lead2_Ablation.ipynb), cells0–1; thử bỏ lead2 của B2 | K → `V4.1_screen.json`, component predictions | Ensemble **0,95106075**, gate false (nguồn: `version/Submit_V4/outputs/V4.1.zip::full/V4.1/V4.1_screen.json`). Không đi vào V5.1; LB riêng ⚠️ KHÔNG TÌM THẤY |
| V4.2 ← V3 | [V4_2_Amount_Hierarchical_TE.ipynb](../../version/Submit_V4/notebooks/V4_2_Amount_Hierarchical_TE.ipynb), cell0; hierarchical amount TE | K → `V4.2_screen.json` | Ensemble **0,95107043**, gate false (nguồn: `version/Submit_V4/outputs/V4.2.zip::full/V4.2/V4.2_screen.json`); LB riêng thiếu |
| V4.3 ← V3 | [V4_3_Merchant_Channel_GLM.ipynb](../../version/Submit_V4/notebooks/V4_3_Merchant_Channel_GLM.ipynb), cell0; thêm merchant×channel vào A4 | K → `V4.3_screen.json` | Ensemble **0,95107039**, gate false (nguồn: `version/Submit_V4/outputs/V4.3.zip::full/V4.3/V4.3_screen.json`); LB riêng thiếu |
| V4.4 ← V3 | [V4_4_Nested_GLM_XGBoost.ipynb](../../version/Submit_V4/notebooks/V4_4_Nested_GLM_XGBoost.ipynb), cell0; thay offset C2 bằng A4 | K → `V4.4_screen.json` | Ensemble **0,95105158**, thắng **1/5** folds, gate false (nguồn: `version/Submit_V4/outputs/V4.4.zip::full/V4.4/V4.4_screen.json`); không đưa vào V5.1 |
| V4.5 — cổng xác nhận | [V4_5_Final_Confirmation.ipynb](../../version/Submit_V4/notebooks/V4_5_Final_Confirmation.ipynb), cells0,3; nhận đủ screen JSON/NPZ V4.1–V4.4 để chọn, cộng CSV/bank V3 khi retrain | K → decision/CSV nếu đủ điều kiện | Thiết kế split **137**; không có ứng viên V4 qua cổng nên không có kết quả xác nhận mới được tìm thấy (nguồn: [lịch sử](../experiment_history.md), hàng V4.5) |
| V5.2 ← V3 | [V5_02_Residual_Interactions.ipynb](../../version/Submit_V5/Notebooks/V5_02_Residual_Interactions.ipynb), cell0 | K, TASK residual → `pair_screen.json`, các bảng scan | Ensemble **0,95107708**, không đổi/gate false (nguồn: `version/Submit_V5/Output/V5.2.zip::s6e11_v5/full/residual/pair_screen.json`); không sửa bản V5.1 |
| V5.3 ← V3 | [V5_03_Original_Data.ipynb](../../version/Submit_V5/Notebooks/V5_03_Original_Data.ipynb), cell0; thêm CSV gốc Udit Jain theo config | K, TASK external → external screen; cần dataset ngoài được nêu trong notebook | Báo cáo ngoài workspace ghi ensemble **0,95104797**, **1/5** fold thắng; ZIP gốc ⚠️ KHÔNG TÌM THẤY trong workspace (nguồn: `C:/Users/ADMIN/Downloads/Bao_cao_tom_tat_V5_1_den_V5_6_S6E11.md`, bảng V5.3). Chỉ là kết quả tài liệu, chưa audit artifact |
| V5.4 ← V3 | [V5_04_Pairwise_Ranking.ipynb](../../version/Submit_V5/Notebooks/V5_04_Pairwise_Ranking.ipynb), cell0; ranking thay C2 hoặc B6 | K, TASK ranking → hai screen riêng | Tài liệu ghi XGB **0,95105515**, LGB **0,95107486**, không qua gate (nguồn: cùng báo cáo Downloads, bảng V5.4); thiếu ZIP gốc workspace |
| V5.5 ← V3 | [V5_05_EBM_ExtraTrees.ipynb](../../version/Submit_V5/Notebooks/V5_05_EBM_ExtraTrees.ipynb), cell0 | K, TASK families → ExtraTrees/EBM screen hoặc skip status | Tài liệu ghi ExtraTrees ensemble **0,95106563**, EBM thiếu dependency/chưa chạy (nguồn: cùng báo cáo Downloads, bảng V5.5). Không đánh đồng với nhánh EBM V6 đã chạy |
| V5.6 ← V3 | [V5_06_Fixed_Rounds.ipynb](../../version/Submit_V5/Notebooks/V5_06_Fixed_Rounds.ipynb), cell0; fixed rounds C2/B6/D2 | K, TASK stopping → từng screen | Tài liệu ghi **0,95106908 / 0,95107270 / 0,95107258** tương ứng C2/B6/D2 (nguồn: cùng báo cáo Downloads, bảng V5.6); thiếu ZIP gốc. Code hiện tại nói đối chứng và ứng viên cùng dùng **90% outer train**, mâu thuẫn mô tả lịch sử tăng lên toàn outer train (nguồn: notebook cell0; `reports/experiment_history.md`, hàng V5.6) |
| V5.7 — cổng xác nhận | [V5_07_Confirm_137.ipynb](../../version/Submit_V5/Notebooks/V5_07_Confirm_137.ipynb), cells0,4; nhận FULL screen JSON/NPZ V5.2–V5.6, cặp file cùng thư mục; CSV/bank V3 và external CSV phù hợp nếu cần | K → decision và CSV nếu có winner | Split **137** theo thiết kế; kết quả xác nhận ⚠️ KHÔNG TÌM THẤY (nguồn: [lịch sử](../experiment_history.md), hàng V5.7; báo cáo Downloads phần quyết định) |
| V6 ← V3, nhánh phụ | [V6_S6E11_EBM_Residual_Digit.ipynb](../../version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb), cell0; CSV+bank V3 | K → `screening.csv`, `components.csv`, `weights.csv`, NPZ | Tốt nhất ghi `simplex_EBM_Digit` **0,9511032488** nhưng chỉ **3/5** folds thắng, gate false; không có submission mới qua gate (nguồn: `version/Submit_V6/outputs/v6.zip::s6e11_v6/run_k6_csins/screening.csv`) |
| V7.2 ← Grandmaster A | [GM_02_Full_Refit.ipynb](../../version/Submit_V7/notebooks/GM_02_Full_Refit.ipynb), cell0; CSV, tái lập hệ GM | K → GM OOF, full-refit logits và CSV | Baseline OOF **0,95127860**, không là OOF full refit hoặc blend B (nguồn: `version/Submit_V7/outputs/V7.2.zip::gm_full_refit/full/full_refit_summary.json`; [AGENTS](../../AGENTS.md)) |
| V7.3 ← Grandmaster A | [GM_03_Inner3_vs_Inner5.ipynb](../../version/Submit_V7/notebooks/GM_03_Inner3_vs_Inner5.ipynb), cell0 | K → summary/OOF so inner offset folds | Stack **0,95129101** và **0,95127991** cho inner3/inner5; inner5 thắng **2/10** folds (nguồn: [AGENTS](../../AGENTS.md), hai mốc cố định; `version/Submit_V7/outputs/V7.3.zip::gm_inner_comparison/full/`). Nhánh GM, không là V3/V5.1 |

<a id="ngoai-luong"></a>
## 5. Các notebook đánh số trong workspace

Các dòng dưới đều là **[Sự thật từ repo]**. Nguồn notebook ở mỗi dòng xác định input/output và
đường chạy K; nguồn report ở cột cuối xác định scope/kết quả. Nơi chưa có metric phù hợp ghi
thiếu, không lấy cấu hình hoặc ngưỡng kỳ vọng làm điểm đã đạt.

### 5.1. NB00–15: GM và hậu-stack; liên hệ với V5.1 là baseline hoặc phối test

**[Sự thật từ repo]** Các nhánh GM mở rộng NB01–10 khai báo đối chứng trên **10-fold seed2026**;
nguồn artifact chung là `gm_inner3_oof.npz` từ V7.2. Các CSV A/V5.1 là anchors hoặc dùng phối
test, không thay thế OOF. NB11–15 tiếp tục các artifact hậu-stack trên nền GM; số CV được ghi
chỉ có ý nghĩa trong đúng phiên và biến thể. Nguồn: notebook NB01–10 cells0,1,4;
[NB11](../../notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb) và
[NB12](../../notebooks/12_GM_PostStack_RobustDensity_MultiSeed.ipynb), cells0–1;
[lịch sử](../experiment_history.md), ghi chú artifact và các hàng NB11–15.

**[Sự thật từ repo]** Tên artifact quan trọng cho đường chạy: NB01–04 và NB06–09 xuất
`gm8_oof_and_meta.npz`; NB05 xuất `superstack_oof_and_meta.npz`; NB10 xuất
`gm_fe_v2_inner3_oof.npz` và `gm_fe_v2_full_refit_test_logits.npz`; NB11 xuất
`poststack_recipe851005_oof_and_test_logits.npz`; NB12 xuất
`nb12_12a_12b_oof_and_test_logits.npz`; NB13 xuất `nb13_fev2_oof_and_test_logits.npz`;
NB14 xuất `nb14_orthogonal_oof_and_test_logits.npz`; NB15 xuất bảng selector và các CSV slot.
Nguồn: source notebook tương ứng ở bảng dưới, cell0/config và cell export cuối;
NB01–04/NB06–10 cell12, NB05 cell8, NB11 cell10, NB12 cell12, NB13–15 cell0.

| Notebook gốc | Parent/input → output; đường chạy | CV/LB và vị trí |
|---|---|---|
| [00_GM80_V51_20](../../notebooks/00_GM80_V51_20.ipynb), cells0–4 | `gm_test.csv` + `v51_refit_test.csv` + sample → `submission.csv` blend B, baseline A, probability-blend candidate; K, không train | Không có OOF B. Public A **0,95154**, B **0,95162** là số lịch sử (nguồn: [experiment_history](../experiment_history.md), hai mốc). Đây là dùng output V5.1 sau khi nó đã tồn tại |
| [01_StLGB_CatRel](../../notebooks/01_GM8_StLGB_CatRel.ipynb), cell0 | GM/V7.2 artifacts + CSV A/V5.1 + competition → GM8/anchored/blend candidates và OOF; K | Thiết kế GM10-fold; chỉ smoke được tìm thấy, CV/LB FULL ⚠️ KHÔNG TÌM THẤY (nguồn: [timeline](../onboarding/03_timeline.md), §5.1 hàng01) |
| [02_IntSpline_GLM](../../notebooks/02_GM8_IntSpline_GLM.ipynb), cell0 | Cùng nền GM; thêm GLM riêng → GM8/anchored/blend outputs; K | Chỉ smoke, chưa FULL được xác minh (nguồn: timeline §5.1 hàng02). Không thay GLM offset V3 |
| [03_OrdCat_CatBoost](../../notebooks/03_GM8_OrdCat_CatBoost.ipynb), cell0 | Nền GM + nhánh CatBoost → candidate GM8/OOF; K | Smoke có surrogate; chưa bằng chứng FULL CatBoost nhánh này (nguồn: timeline §5.1 hàng03; [experiment_log](../experiment_log.md), smoke03) |
| [04_RankGauss_ResMLP](../../notebooks/04_GM8_RankGauss_ResMLP.ipynb), cell0 | Nền GM + residual MLP → candidate GM8/OOF; K | Chỉ smoke, không phải RealMLP trong NB37; FULL/LB thiếu (nguồn: timeline §5.1 hàng04) |
| [05_MultiBranch_SuperStack](../../notebooks/05_GM_MultiBranch_SuperStack.ipynb), cell0 | Artifact các nhánh GM mở rộng → pool/selection/CSV; K | Smoke với branch fixtures, chưa FULL (nguồn: timeline §5.1 hàng05). Không là parent V5.1 |
| [06_GlobalAUC_XGB](../../notebooks/06_GM8_GlobalAUC_XGB.ipynb), cell0 | GM + nhánh XGB mục tiêu BCE/pairwise → GM8 outputs; K | Chỉ smoke; không có FULL/LB xác nhận (nguồn: timeline §5.1 hàng06) |
| [07_PeriodicFourier_DCNv2](../../notebooks/07_GM8_PeriodicFourier_DCNv2.ipynb), cell0 | GM + Fourier/DCNv2 → candidates; K | Chỉ smoke; không nhập vào bản V5.1 gốc (nguồn: timeline §5.1 hàng07) |
| [08_Focal_DistEB_LGB](../../notebooks/08_GM8_Focal_DistEB_LGB.ipynb), cell0 | GM + focal LGB/EB → candidates; K | Có kiểm kỹ thuật/smoke, chưa FULL/LB (nguồn: timeline §5.1 hàng08) |
| [09_Nystroem_KernelGLM](../../notebooks/09_GM8_Nystroem_KernelGLM.ipynb), cell0 | GM + kernel GLM → candidates; K | Chỉ smoke; FULL/LB thiếu (nguồn: timeline §5.1 hàng09) |
| [10_PreprocV2_EndToEnd](../../notebooks/10_GM80_PreprocV2_EndToEnd.ipynb), cell0 | Thay preprocessing trong GM rồi refit/phối V5.1 → CSV ứng viên; K | Public **0,95156**, thấp hơn B **0,95162**; dừng cấu hình này (nguồn: [experiment_history](../experiment_history.md), hàng NB10). `PreprocV2` không phải release V2/V3 |
| [11_NewtonEDA_Refit](../../notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb), cell0 | Nền GM + các hậu-stack → OOF, NPZ, nhiều CSV; K | D OOF **0,95128906**, public **0,95195**; nhánh Amount Hole public **0,95188** (nguồn: [README kết quả](../README_Best_PublicLB_095195.md); timeline §5.1 hàng11) |
| [12_RobustDensity_MultiSeed](../../notebooks/12_GM_PostStack_RobustDensity_MultiSeed.ipynb), cell0 | NB11 artifacts; co biên/meta/robust density/multi-seed → NPZ/CSV; K | MultiSeed3 OOF **0,95128683**, public **0,95195**; RD/OptMeta không thay mốc public (nguồn: [experiment_history](../experiment_history.md), hàng NB12; timeline §5.1 hàng12). V5.1 chỉ tham gia nhánh phối test riêng nếu gắn |
| [13_FEv2_Peakiness_Stealth](../../notebooks/13_GM_PostStack_Stage2_FEv2_Peakiness_Stealth.ipynb), cell0 | Artifact NB11/NB12 + feature tầng sau → OOF/NPZ/CSV; K | Anchor 03b được tổng hợp OOF **0,95145913**, public **0,95200** (nguồn: [experiment_log](../experiment_log.md), mục20,22; timeline §5.1 hàng13). Không là tổ tiên V3 |
| [14_Orthogonal_CatBoost_FocalLGB](../../notebooks/14_GM_PostStack_Orthogonal_CatBoost_FocalLGB.ipynb), cell0 | NB11 artifact + V7.2 GM OOF + GM CSV bắt buộc; thêm nhánh CB/focal → candidate NPZ/CSV; K. NB13 là context/đối chiếu | Các public ghi **0,95183 / 0,95192**, bị loại khỏi safe pool; kết quả thuộc revision v4, không tự gán mọi revision source hiện tại (nguồn: timeline §5.1 hàng14; experiment_log mục19,21) |
| [15_SuperMeta_PrivateSafe_Selector](../../notebooks/15_GM_PostStack_SuperMeta_PrivateSafe_Selector.ipynb), cell0 | NB11 output + GM CSV bắt buộc; NB12/NB13 và V5.1 CSV được khuyến nghị/tùy chọn → selector/two-slot CSVs, nhánh phối test riêng; K | Giữ anchor **0,95200**, không có public mới cho mọi candidate; mô phỏng private không là Kaggle private (nguồn: timeline §5.1 hàng15; experiment_log mục22) |

### 5.2. NB16–29: Champion Layer-2 và nhánh Atomic/LocalRisk

**[Sự thật từ repo]** Các notebook trong §5.2–5.4 cần CSV cuộc thi cùng các artifact được nêu,
trừ NB31 là công cụ chỉ đọc cache/metadata và không đọc competition/champion. Tên source trong
dòng NB16/NB17 mô tả nguồn code đã nhúng, không phải yêu cầu gắn thêm notebook đó khi chạy.
Nguồn: notebook tương ứng cell0; [NB31](../../notebooks/31_H30_Partial_OOF_Audit_NoTrain.ipynb), cell0.

| Notebook gốc | Parent/input → output; đường chạy | CV/LB và vị trí |
|---|---|---|
| [16_DependencyFix](../../notebooks/16_GM_V2_Audit_DependencyFix.ipynb), cells0–1 | Source `GLM/S6E11_GM_V2_Audit.ipynb` đã nhúng; runtime input CSV cuộc thi → `gm_v2_audit_results.zip`; K | Lỗi dependency, không có mô hình thắng mới (nguồn: [dependency report](../GLM_Audit_20261129_DependencyFailure.md)). `v2` này là audit/Champion source, không là bí danh release V2 của V3 |
| [17_ContextQuantiles](../../notebooks/17_GLM_Champion_ContextQuantiles_OOF_Holdout.ipynb), cells0,3 | Champion_final source đã nhúng + CSV cuộc thi; historical CSV tùy chọn → candidate/control full-refit CSV + `champion_cq12_results.zip`; K | OOF **3-fold** + holdout **15%** theo thiết kế; control **0,9507530473** → candidate **0,9507576175**; public gốc/control/candidate **0,95219/0,95218/0,95216**, không promote (nguồn: [report17](../17_Champion_CQ12_FULL_results_20261130.md)) |
| [18_Artifact_Audit](../../notebooks/18_Final95237_Artifact_Audit.ipynb), cell0 | ZIP95.237 + Champion/A/V5.1 CSV làm anchors → `final95237_audit/` summary/hash/CSV; K CPU | Không train/OOF mới. Source ghi Experimental Outer3 **0,9508713541**, public người dùng báo **0,95237** (nguồn: [report18](../18_Final95237_ZIP_Audit_20261130.md)). A/V5.1 chỉ so test |
| [19_SmootherL2_320](../../notebooks/19_Experimental_SmootherL2_320.ipynb), cell0 | CSV competition + Experimental gốc/ZIP95.237 → control/candidate CSV, `results_h19.zip`; K | **3 outer folds**; control **0,950874787600** → candidate **0,950877025580**; public candidate **0,95236**, gốc **0,95237**; INCONCLUSIVE (nguồn: [report19](../19_SmootherL2_FULL_results_20261130.md)) |
| [20_Fixed_Rank20](../../notebooks/20_Experimental_Fixed_Rank20.ipynb), cell0 | Cache đầy đủ NB19 + competition → `submission_h20_global_rank20.csv`, `results_h20.zip`; K CPU không train | OOF **0,950860284044**, REJECT (nguồn: [report20](../20_Fixed_Rank20_FULL_results_20261130.md)); LB candidate thiếu |
| [21_Conditional_Rank20](../../notebooks/21_Experimental_Conditional_Rank20.ipynb), cell0 | Output NB20 → `submission_h21_conditional_rank20.csv`, `results_h21.zip`; K CPU | OOF **0,950858090624**, REJECT (nguồn: [report21](../21_Results_and_23_Feature_Handoff.md)); LB candidate thiếu |
| [22_Cache_Recovery](../../notebooks/22_Recover_H20_Cache_CPU.ipynb), cell0 | Output NB19/NB20 bị ngắt → recovered OOF/inventory/`resume_all_checkpoints.zip`; K CPU | Recovery, không fit hoặc tạo chiến thắng metric (nguồn: [recovery handoff](../20_21_CPU_CacheOnly_Handoff.md)) |
| [23_RiskConditional_Atomic](../../notebooks/23_Experimental_RiskConditional_Atomic.ipynb), cell0 | Trở về control NB19, không lấy NB21 rejected làm mô hình nền → `submission_h23_risk_atomic.csv`, `results_h23.zip`; K | OOF **0,950875601501**, public **0,95236**, REJECT (nguồn: [report23](../23_Results_and_24_LocalTargetRisk_Handoff.md)) |
| [24_LocalTargetRisk](../../notebooks/24_Experimental_LocalTargetRisk.ipynb), cell0 | Control/cache NB19 → `submission_h24_local_risk.csv`, `results_h24.zip`; K | OOF **0,950897680630**, public **0,95239**; giữ mốc development/public (nguồn: [report24](../24_Results_and_25_ContextRisk_Handoff.md)) |
| [25_ContextLocalRisk](../../notebooks/25_Experimental_ContextLocalTargetRisk.ipynb), cell0 | NB19+NB24 → `submission_h25_context_risk.csv`, `results_h25.zip`; K; default giữ NB24 | OOF **0,950906144310**, public **0,95239**, INCONCLUSIVE dưới gate (nguồn: [report25](../25_Results_Ceiling_Assessment_and_26_Handoff.md)) |
| [26_MatchedReference](../../notebooks/26_Experimental_MatchedReference_Inference.ipynb), cell0 | NB25 → `submission_h26_matched_reference.csv`, `results_h26.zip`; K, không refit | OOF **0,950901505519**, REJECT. Public **0,95237** chỉ có ngữ cảnh, chưa gắn chắc CSV (nguồn: [handoff26](../HANDOFF_S6E11_AFTER_NB26_20261130.md)) |
| [27_OffsetXGB_LocalRisk](../../notebooks/27_Experimental_OffsetXGB_LocalTargetRisk.ipynb), cell0 | NB19+NB24, thay nhánh XGB → candidate riêng/`results_h27.zip`, default NB24; K | OOF **0,950904218441**, public **0,95239** gắn candidate đã xác nhận; INCONCLUSIVE (nguồn: [report27](../27_OffsetXGB_FULL_results_20261201.md)) |
| [28_Curvature](../../notebooks/28_Experimental_Curvature_LocalTargetRisk.ipynb), cell0 | NB19+NB24, đổi penalty smoother → candidate riêng/`results_h28.zip`; K | OOF **0,950896508875**, REJECT; public **0,95239** chưa gắn chắc tên candidate (nguồn: [report28](../28_FULL_results_and_branch_stop_20261201.md)) |
| [29_LinearLeaf](../../notebooks/29_Experimental_LinearLeaf_LGB4.ipynb), cell0 | NB19+NB24, đổi learner LGB → `submission_h29_linear_leaf.csv`, `results_h29.zip`; K | FULL/LB ⚠️ KHÔNG TÌM THẤY; chỉ bằng chứng kỹ thuật (nguồn: [handoff29](../29_LinearLeaf_LGB4_Handoff.md)) |

### 5.3. NB30–37: Ultimate/C61/C68/M — nhánh nguồn khác

| Notebook gốc | Parent/input → output; đường chạy | CV/LB và vị trí |
|---|---|---|
| [30_Five_Ablations](../../notebooks/30_Ultimate_Five_Ablations.ipynb), cell0 | Ultimate/C61 source + competition + CSV C61 → `results_h30.zip`, các arm H30–H34; K | Thiết kế **5 outer folds seed42**, kết quả bị ngắt; không có full OOF (nguồn: [plan30](../30_Ultimate_Five_Ablations_Plan.md); [audit31](../31_Kaggle_Audit_Results_20261206.txt)) |
| [30_Resume](../../notebooks/30_Ultimate_Five_Ablations_Resume.ipynb), cell0 | Giữ recipe NB30 + cache bị ngắt → recovery/checkpoint; K | Cùng thí nghiệm, không cộng thêm một mô hình/chiến thắng (nguồn: [timeout recovery](../30_Timeout_Recovery_20261205.md)) |
| [31_Partial_OOF_Audit](../../notebooks/31_H30_Partial_OOF_Audit_NoTrain.ipynb), cell0 | Chỉ cache/metadata NB30 → `h30_partial_audit.zip`; K CPU, không train/submission | **279.984** held IDs ở **2** outer folds; control **0,9509900527**, H33 tăng **6,615 ppm**, chỉ partial (nguồn: [audit31](../31_Kaggle_Audit_Results_20261206.txt)) |
| [32_H33_Confirmation](../../notebooks/32_H33_Confirmation.ipynb), cell0 | NB30 Output + NB31 `h31_audit` + recovery H33 mới nhất + competition → validation metric/recovery ZIP, không submission; K | Sau **4** folds: control **0,9524911621**, H33 **0,9524893128**; dừng vì confirmation không đạt gate, chưa full5 (nguồn: [decision34](../34_H33_Confirmation_Decision_20261207.txt)) |
| [35_FullRefit_Only](../../notebooks/35_Champion_FullRefit_Only.ipynb), cell0 | C61/Ultimate gốc + competition; không cần H33 → `submission_full_refit_only.csv`, recovery; K | Thử tỷ lệ test **70/30→100/0**. Public/private gốc **0,95158/0,94861**, candidate **0,95167/0,94858**; không thay C61 (nguồn: [decision35](../36_NB35_FULL_Decision_20261207.txt)). Khác V5.1 full refit của V3 |
| [36_Balanced_Replicas](../../notebooks/36_Champion_Balanced_Replicas.ipynb), cell0 | C61 và cache NB35 tùy chọn → candidate/recovery ZIP; K | Thiết kế outer5, tăng replicas; FULL/LB ⚠️ KHÔNG TÌM THẤY (nguồn: [handoff36](../36_Balanced_Replicas_Kaggle_Handoff_20261207.txt)) |
| **[37_Rebuild_MLDL_Blend_Champion68](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb)**, cells0,6,8 | CSV C68 chính xác + source M nhúng + competition → C68, M_rebuilt, blend75/25 và50/50, `results_nb37.zip`; K | M legacy metaOOF **0,9517736692**; blend chưa có matched whole OOF (nguồn: [FULL37](../40_NB37_FULL_Results_20261208.txt)). Latest user-reported private/public **0,94893/0,95240** (nguồn: [review70](../70_ML_Reports_Critical_Review_20261211.md), mở đầu và §§8,10). Không suy ra SHA của lần nộp mới chỉ từ score; không phải bản con trực tiếp của V5.1 |

Các nhãn H30–H34 là arm thử nghiệm trong NB30, không phải năm notebook độc lập; không có file
notebook số33/34 trong inventory hiện tại. Nguồn: [source inventory](_evidence/source_inventory.json),
`notebooks`; [NB30](../../notebooks/30_Ultimate_Five_Ablations.ipynb), cell0.

### 5.4. NB38–44: kiểm chứng/thử thay nhánh của NB37

| Notebook gốc | Parent/input → output; đường chạy | Scope/kết quả mới nhất có bằng chứng |
|---|---|---|
| [38_Regularized_Blend](../../notebooks/38_Regularized_C68_M_Blend_Nested.ipynb), cell0 | NB37 endpoints+competition+resume → `results_nb38.zip`/cache; K | Thiết kế outer5; chỉ có paired held jobs, dừng vì chi phí, chưa whole OOF/LB mới (nguồn: [partial38](../43_NB38_PARTIAL_Results_20261208.txt); [cost decision](../48_NB38_Cost_Decision_20261209.txt)) |
| [39_Cached_Weight_Screen](../../notebooks/39_Cached_Holdout_Weight_Screen.ipynb), cell0 | Paired cache NB38 + CSV NB37 → holdout metric/ZIP; K CPU, không retrain endpoints | Holdout fixed50 **0,950115658423**, learned **0,950079083826**, REJECT; không whole OOF (nguồn: [report39](../47_NB39_Holdout_Results_20261208.txt)) |
| [40_Margin_Calibration](../../notebooks/40_MLDL_Margin_Calibration_Screen.ipynb), cell0 | NB37 full output +competition → pillar OOF/metric `results.zip`; K | Matched pillar **10-fold seed2026**; primary **+2,503 ppm**, secondary M **+0,698 ppm**, không qua gate; không OOF blend (nguồn: [report40/41](../53_NB40_NB41_FULL_Results_20261209.txt)) |
| [41_RealMLP_32](../../notebooks/41_MLDL_RealMLP_32_Screen.ipynb), cell0 | Cùng NB37, thử riêng RealMLP → pillar OOF/metric ZIP; K | Primary **+16,045 ppm**, secondary M **−2,470 ppm**, không qua gate (nguồn: cùng report40/41). Không cộng với hiệu ứng NB40 |
| [42_EBM_Digit_Nominal](../../notebooks/42_MLDL_EBM_Digit_Nominal_Screen.ipynb), cell0 | Cùng NB37, đổi biểu diễn digit EBM → pillar OOF/metric ZIP; K | Primary **−422,707 ppm**, secondary M **−6,149 ppm**, REJECT (nguồn: [report42](../58_NB42_FULL_Results_20261209.txt)) |
| [43_Clean_Indicator](../../notebooks/43_MLDL_F03a_Clean_Indicator_Screen.ipynb), cell0 | Cùng NB37, thêm is_clean vào F03a → pillar OOF/metric ZIP; K | Primary **−165,563 ppm**, secondary M **−17,679 ppm**, REJECT (nguồn: [report43](../63_NB43_FULL_Results_20261210.txt)) |
| [44_Fixed_Champion_Outer_Validation](../../notebooks/44_NB37_Fixed_Champion_Outer_Validation.ipynb), cells0,2 | Competition+CSV NB37+resume tùy chọn; fixed model, không học alpha → `results_nb44.zip`, `outer_oof.csv`, fold metrics; K | Outer0 paired hoàn tất **139.992** held IDs: C68 **0,950261162012**, M **0,950503403430**, fixed50 **0,950570630716**; chưa full5 (nguồn: [report71](../71_NB44_Outer0_Results_20261212.txt)). Outer1 M còn dở (nguồn: [report75](../75_NB44_Fold1_Partial_20261212.md)) |
| [44_Continue_Outer_Folds](../../notebooks/44_NB37_Continue_Outer_Folds_1_to_4.ipynb), cells0,2 | Cùng engine/recipe NB44 + recovery → cumulative checkpoint; K | Bản vận hành chọn/resume fold, không có score mô hình mới riêng (nguồn: [handoff72](../72_NB44_Continue_Folds_1_to_4_20261212.md); report75) |
| [44_Auto_All_Folds_25h](../../notebooks/44_NB37_Auto_All_Folds_25h.ipynb), cells0,2 | Starter ZIP đã gồm CSV/cache +competition → `results_nb44_autorun.zip`; K | Scheduler/checkpoint thay đổi, numerical engine/model giữ nguyên. Starter chỉ có paired outer0; **25 giờ** là allowance cấu hình, không phải runtime đã hoàn tất/full validation (nguồn: [handoff76](../76_NB44_Autorun_Kaggle_Handoff_20261212.md), đầu file và phần trạng thái) |

<a id="nguon-khac"></a>
## 6. Các nguồn không đánh số cần có chỗ đứng

Toàn bộ bảng là **[Sự thật từ repo]**; không coi chữ `v2/v3` trong mọi tên file là cùng hệ với
V2 release/V3 research của luồng chuẩn.

| Nguồn | Quan hệ/input → output | CV/LB hoặc vai trò; source |
|---|---|---|
| [references/S6E11_Grandmaster.ipynb](../../references/S6E11_Grandmaster.ipynb) | CSV → hệ GM7/CSV A; parent V7 và các nhánh GM NB01–15 | Source **10 folds seed2026**, public A **0,95154** (nguồn: notebook cells0,10–18; [AGENTS](../../AGENTS.md)). Không trực tiếp đọc V3 bank để sinh A |
| [GLM/S6E11_GM_V2_Audit.ipynb](../../GLM/S6E11_GM_V2_Audit.ipynb) | Review/audit Champion Layer-2 → nguồn cho NB16 | `v2` thuộc nhánh GLM audit, không phải tên phát hành V2 của V3 (nguồn: notebook cell0; [dependency report](../GLM_Audit_20261129_DependencyFailure.md)) |
| [GLM/S6E11_EDA_Research_v3.ipynb](../../GLM/S6E11_EDA_Research_v3.ipynb) và `GM_L2_Research_v3.zip` | Nghiên cứu EDA/Layer-2 khác → đề xuất/diagnostics | `v3` không phải ensemble V3 research đang dẫn tới V5.1 (nguồn: notebook cell0; [onboarding nguồn](../onboarding/PROJECT_OVERVIEW.md), danh mục GLM/nguồn) |
| `GLM/6E11_GM_L2_Champion_Final-20261128T101654Z-1-001.zip` | Champion Layer-2 đã có → NB17 và đối chứng Atomic | Public lịch sử **0,95219**, khác A/B; CSV SHA `ee4d6807…bb14` (nguồn: [report18](../18_Final95237_ZIP_Audit_20261130.md), mục kiểm tra và công thức) |
| `S6E11_Final_Results_95.237.zip` | Nghiên cứu AtomicV2/TripleSmooth trên Champion Layer-2 → NB18/19/LocalRisk | Public Experimental **0,95237** được người dùng xác nhận; không tự gán score này cho Primary (nguồn: cùng report18, đoạn đầu). Đã giải nén bản sao vào [_evidence/tmp_final95237/](_evidence/tmp_final95237/) theo yêu cầu prompt; CRC hợp lệ (nguồn: source inventory `final95237_temporary_extraction`) |
| C61/Ultimate và C68 | Các endpoint nguồn thuộc nhánh Ultimate; C61 liên quan NB30/35/36, C68 là một endpoint của NB37 | Không đổi tên NB24 thành C68. Hồ sơ nhận C68 và xác minh source/CSV ở `outputs/champion94868_drive_audit_20261207/` (nguồn: [architecture69](../69_NB37_Architecture_and_Results_20261211.md), mục C68; NB37 cell0) |
| M / M_rebuilt | Source M nhúng trong NB37; train từ CSV, phối với C68 | M_rebuilt là endpoint riêng của NB37, không tự nhận prediction V5.1 làm một pillar (nguồn: NB37 cells6,8; report69 mục M). Historical M CSV cũ và M_rebuilt cần tách (nguồn: [report70](../70_ML_Reports_Critical_Review_20261211.md), §8) |

<a id="khoang-trong"></a>
## 7. Mâu thuẫn và khoảng trống cần giữ công khai

| Mã | Phát hiện và cách đối chiếu | Tác động lên bộ tài liệu tiếp theo |
|---|---|---|
| G01 — tên V2/V3 | **[Sự thật từ repo]** Release V2 và research V3 trùng CSV nguyên byte; các `GLM … v2/v3` lại là hệ khác (nguồn: luồng chuẩn §1,5; bảng §6 trên) | Dùng tên `V3 research (release V2)` xuyên suốt, không thêm một tầng giả |
| G02 — đường scratch chưa đủ | **[Sự thật từ repo]** V3 độc lập có thể train từ CSV, nhưng notebook phát hành không tự export đầy đủ bank/manifest để V5.1 đọc (nguồn: luồng chuẩn §7; lineage audit `dependency_findings`) | Khi mô tả tái lập phải nêu bước export, không hứa chỉ chạy hai notebook nguyên trạng |
| G03 — V5.3–V5.6 thiếu artifact | **[Sự thật từ repo]** `experiment_history.md` ghi chưa tìm thấy output; báo cáo Downloads lại có kết quả và tên ZIP (nguồn: lịch sử hàng V5.3–V5.6; `C:/Users/ADMIN/Downloads/Bao_cao_tom_tat_V5_1_den_V5_6_S6E11.md`, bảng kết quả và đoạn Nguồn số liệu) | Ghi là kết quả tài liệu chưa audit ZIP. Cần các gói `results (5).zip`, `V5.4.zip`, `V5.5.zip`, `results (5)(1).zip` đúng lịch sử, không cần đổi mốc chính V5.1 |
| G04 — V5.6 mô tả khác code | **[Sự thật từ repo]** Lịch sử mô tả tăng fit lên toàn outer train; cell0 hiện tại nói cả fixed/early-stop dùng cùng **90%** outer train (nguồn: notebook V5.6 cell0; lịch sử hàng V5.6) | Chưa chọn một mô tả cho run lịch sử khi thiếu ZIP chứa executed source/config; tách code hiện tại và kết quả tài liệu |
| G05 — source metric ZIP ghi sai tên | **[Sự thật từ repo]** Một số đường dẫn trong lịch sử là tên tóm tắt không đúng member thật: V4 dùng `<V4.x>_screen.json`; V5.2 là `pair_screen.json`; V7.2 là `full_refit_summary.json` (nguồn: các ZIP/members ở §4) | Dẫn member thật; không lặp lại đường dẫn `summary.json` hoặc CSV không hiện diện |
| G06 — điểm V6 khác ghi chép | **[Sự thật từ repo]** `residual_std` p-value trong `v6.zip::s6e11_v6/run_k6_csins/screening.csv` là **0,4304316259**; lịch sử ghi **0,506** (nguồn: CSV gốc; experiment_history hàng V6) | Khi viết sâu ưu tiên CSV và nêu sai lệch; không dùng p này như bằng chứng toàn pipeline |
| G07 — thang/cùng file | **[Sự thật từ repo]** V1 là rank score; V3/V5.1 là probability. CSV V3 companion trong V5.1 ZIP không cùng byte CSV V3 gốc nhưng maxdiff **1,4432899320127035e-15** (nguồn: lineage audit `V3_original_vs_V51_companion_test_only`; README V1) | Kiểm thang và ID; không gọi hai file cùng SHA, không dùng probability calibration để so rank thô |
| G08 — phạm vi OOF | **[Sự thật từ repo]** Không có OOF riêng của V5.1 policy/full-refit hoặc B; chữ nested/proof trong tài liệu V3 chưa giải quyết hết phụ thuộc meta và selection (nguồn: luồng chuẩn §6,9; [V5.1 end-to-end](../V51_EndToEnd_Explained_20261212.md), §§15,20–21) | Tách số historical, technical validation và kết luận cải thiện tổng quát; không bịa thêm OOF |
| G09 — cột score ảnh V5.1 | **[Sự thật từ repo]** Có số **0,94843** nhưng ảnh không chứa tiêu đề cột (nguồn: báo cáo V5.1 ngày12/12, phần kết quả; ảnh trong cuộc trò chuyện) | Chưa tự gọi private. Có thể xác nhận từ ảnh đủ tiêu đề hoặc tên cột do người dùng nêu |
| G10 — tổng hợp NB37/NB44 cũ | **[Sự thật từ repo]** `onboarding/03_timeline.md` giữ NB37 **0,94882** và NB44 outer0 còn partial; report70 cập nhật NB37 **0,94893/0,95240**, report71 ghi outer0 hoàn tất, report75 ghi outer1 còn partial (nguồn: các report tương ứng) | Dùng record mới hơn đúng scope; không suy ra hash CSV mới chỉ từ score |
| G11 — số notebook không là lineage | **[Sự thật từ repo]** Các bản Resume/Continue/Auto có engine/mô hình giữ nguyên; các nhánh rejected trở về anchor, không nối tất cả theo số (nguồn: các notebook cell0 và report ở §5) | Sơ đồ thuyết trình chỉ đưa mũi tên khi có quan hệ input/phương pháp được ghi |
| G12 — phần lịch sử chưa đủ | **[Sự thật từ repo]** Chưa có trọn notebook/output legacy E0–E7 và chưa kiểm lại toàn bộ notebook Kaggle tham khảo được audit V3 nêu (nguồn: V3_REFERENCE_AUDIT §2–3; luồng chuẩn §4) | Phân biệt lời ghi trong audit với kiểm chứng nguồn trực tiếp; không nhận mọi ý tưởng là tự phát minh |
| G13 — cách đếm V6 | **[Sự thật từ repo]** Lịch sử gọi chín nhánh; `v6.zip::s6e11_v6/run_k6_csins/run_status.json`, `completed`, liệt kê **9** nhãn gồm baseline V3, tức **8** thí nghiệm mới | Không vẽ thành chín kiến trúc ứng viên mới |

**[Suy luận]** Các khoảng trống về nhánh phụ không làm thay đổi mốc cần thuyết trình chính:
V1 → V3 research → V5.1 đã có tên nguồn và đường phụ thuộc rõ. Chúng ảnh hưởng độ chắc của các
bảng so sánh và câu chuyện về những thử nghiệm không đi vào bản cuối. Không suy luận nguyên nhân
thất bại chỉ từ điểm số thấp hơn.

<a id="diem-dung"></a>
## 8. Điểm dừng sau Bước 1

**[Sự thật từ repo]** Bản đồ giữ **3** mốc chính V1/V3/V5.1; V2 là bí danh, V5 là nhãn họ;
toàn bộ **65** notebook ở các thư mục chính được kiểm kê và đặt vào nhóm ở trên, bao gồm những
file trùng implementation và revision vận hành. Nguồn: §§1–6; source_inventory `notebooks`.

Theo prompt, dừng tại đây. Các file giải thích sâu, hình số liệu, kịch bản thuyết trình,
Word/ZIP bàn giao toàn bộ và `99_verification_log.md` thuộc các bước sau, chưa tạo ở lượt này.
Các bước sau có thể sử dụng bản đồ này nhưng phải giữ nhãn sự thật/kiến thức/suy luận và cập nhật
mâu thuẫn nếu đọc sâu code/output làm phát hiện thay đổi.

Nguồn hỗ trợ mới của lượt này chỉ nằm trong `_evidence/`: script kiểm kê, inventory và bản
giải nén tạm của ZIP được yêu cầu. Không sửa notebook/CSV/ZIP/report có sẵn, không train,
không truy cập Kaggle và không tự cài package.
