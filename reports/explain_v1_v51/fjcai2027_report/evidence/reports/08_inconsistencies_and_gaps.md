# Mâu thuẫn, khoảng trống và mức kết luận được phép

Mục lục: [Cách đối chiếu](#method) · [Nguồn gốc và tên](#names) · [Đánh giá](#eval) ·
[Tái lập và code](#repro) · [Nhánh phụ và nguồn lịch sử](#branches) · [Cần bổ sung gì](#need).

Trang này bổ sung cho [bản đồ đã chốt](00_version_map.md), không sửa file ấy hay nguồn gốc.
Đọc cùng [các hạn chế](05_limitations_and_future.md) và [kiểm chứng](99_verification_log.md).
Một khoảng trống không tự là bằng chứng mô hình sai; nó giới hạn điều có thể tuyên bố.

<a id="method"></a>
## Cách đối chiếu và mức chắc chắn

**[Sự thật từ repo]** Thứ tự ưu tiên khi kiểm một khẳng định: byte và ID/giá trị của artifact;
code đúng cell và task; JSON/log của run tương ứng; cuối cùng là mô tả README/history.
Một README là bằng chứng tác giả đã ghi gì, chưa tự chứng minh từng fit đã chạy như mô tả.
Nguồn đối chiếu chính: `reports/V1_V3_V51_Canonical_Flow_20261213.md`;
`outputs/v3_to_v51_lineage_20261213/lineage_audit.json`;
`outputs/v51_model_analysis_20261212/audit.json`;
`_evidence/full/facts.json` trong bộ tài liệu này.

**[Kiến thức nền]** Băm SHA-256 giống nhau chứng minh cùng byte. Khác băm cần kiểm tiếp
schema/ID/giá trị vì có thể chỉ khác định dạng số. Khi nguồn chưa đủ, dùng
**⚠️ KHÔNG TÌM THẤY** thay vì suy một giá trị để lấp ô trống.

Ký hiệu V1-src/V3-src lần lượt trỏ đến notebook gốc trong
`outputs/v3_to_v51_lineage_20261213/sources/`:
`V1_Frozen_original.ipynb`, `V3_Research_archived_as_V2_original.ipynb`.
V51-src là `references/V5_01_Full_Refit.ipynb`; cell đánh từ **0**, gồm cả Markdown.

<a id="names"></a>
## Nguồn gốc, tên phiên bản và file submission

### G01 · V3 research nhưng thư mục phát hành tên V2 — đã giải được

**[Sự thật từ repo]** Research V3 và release `final_release/V2` xuất cùng byte submission,
SHA-256 `2cfae2ca1787437e9739e53cc0d57b7387e85f6eca3d68b78fe3e1e8f8c197bf`.
Lineage còn đối chiếu notebook và bank. Vì vậy bộ tài liệu gọi **V3 research, archive as V2**,
không tạo một bước cải tiến V2 độc lập giữa V1 và V3. Nguồn: Lineage.naming,
submission comparisons; `C:/Users/ADMIN/Downloads/research_v3.zip` và
`C:/Users/ADMIN/Downloads/S6E11_Three_Submitted_Solutions_Archive.zip::final_release/V2/`.

Điều đã rõ: luồng canonical. Điều chưa suy được: mọi file có chữ V2 trong workspace đều
thuộc cùng bản này. `GLM/` và các notebook Audit_v2 có namespace riêng.

### G02 · Tên submission_v5 không chứng minh một phiên bản kiến trúc tên V5

**[Sự thật từ repo]** Thành phần V5.1 được pin bằng đúng member
`version/Submit_V5/Output/V5.1.zip::s6e11_v5/full/refit/submission_v5_full_refit.csv`,
đã sao nguyên byte thành `kaggle_inputs/v51_refit_test.csv`, SHA-256
`10bb0a14b8a9bb8788e11966e566cc2f5b0fd526d92f633d20b9bfb563ba8816`.
Nguồn: AGENTS; Lineage; `outputs/v51_model_analysis_20261212/audit.json`.
Tên file trên ảnh phù hợp nhưng tự nó chưa xác minh được toàn lịch sử submission Kaggle.

### G03 · Companion V3 trong ZIP V5.1 khác byte, gần như cùng giá trị

**[Sự thật từ repo]** `submission_v3_fold_average.csv` cạnh full-refit có SHA khác V3 gốc,
nhưng so đúng ID cho max absolute difference **1,4432899320127035×10^-15** và MAE
**1,5915686681810074×10^-17**. Nguồn: Lineage, phần CSV comparisons.
Chênh lệch này tương ứng mức biểu diễn số khi đọc/ghi; không có bằng chứng một mô hình V3
mới có gain riêng. Không dùng khác SHA đơn lẻ để dựng thêm nhánh lịch sử.

### G04 · NB37 có hệ kế thừa khác — không phải bản thân V5.1

**[Sự thật từ repo]** NB37 rebuild hệ M với GLM helpers, XGB, RealMLP, EBM; C68 là endpoint
khác để phối. V51-src cell5 đọc bank V3, không đọc NB37. Nguồn:
`reports/69_NB37_Architecture_and_Results_20261211.md`, §§3–5;
canonical flow, phần phân biệt NB37.
**[Suy luận]** V1/V3/V5.1 dễ trình bày thành một trục ngắn hơn NB37 vì có ít họ và ít nhánh
đặc trưng hơn; “dễ hiểu” là đánh giá giảng dạy, không phải metric chứng minh chất lượng.

<a id="eval"></a>
## Đánh giá: điều có thể đo và điều chưa được chứng minh

### G05 · Chưa có OOF riêng cho toàn policy V5.1 — ảnh hưởng cao

**[Sự thật từ repo]** V51-src cell12 dựng `changed` bằng OOF cũ từ bank và test mới từ full
fit; cell5 dùng OOF đó để học phối. **⚠️ KHÔNG TÌM THẤY OOF mới đánh giá toàn policy full
refit** trong output đã kiểm. Vì thế số **0,9510770826396684** là V3 legacy OOF, không
được gán thành validation độc lập V5.1. Nguồn: Summary.final_oof_auc; V51-src cells5,12.

Để giải: người phát triển chạy recipe đã khóa trong một protocol outer-held phù hợp,
mọi tầng học từ nhãn nằm trong outer train, lưu query IDs, folds, predictions và metric.
Đây là việc tương lai, không được thay bằng output test/full-refit giả làm OOF.

### G06 · “Nested/zero leakage” trong mô tả mạnh hơn bằng chứng code — ảnh hưởng cao

**[Sự thật từ repo]** V3-src cell17 meta-cross-fit trên bank OOF cố định; có chọn rule trong
equal-rank, standardized-logit và simplex, có leave-one-out diagnostics và secondary meta
seed. Nó không retrain mọi base/transform trong từng meta-train. Nhãn các hàng thuộc
meta-held có thể đã tham gia train những base tạo prediction ở hàng meta-train.
Nguồn: V3-src cells9–17; Summary.all_candidates.

**[Kiến thức nền]** Đây là lý do không nâng meta cross-fitting thành nested end-to-end.
Secondary meta seed chỉ kiểm độ nhạy meta trên cùng bank, chưa đo toàn biến động base.
Không kết luận độ lớn bias nếu chưa có protocol kiểm riêng.

### G07 · Spline V1 fit toàn train+test trước outer CV — scope cần nói rõ

**[Sự thật từ repo]** V1-src cell6 nối merchant-risk train/test rồi fit_transform spline;
splitter outer xuất hiện sau đó. Không dùng y ở bước ấy, nhưng không phải preprocessing
fit chỉ trên outer train. V3-src cell9 fit knots trong `fit_rows`, là thay đổi scope cụ thể.
Nguồn: V1-src cell6, V3-src cell9; không lấy câu “zero leakage” trong Markdown thay code.

**[Kiến thức nền]** Có thể gọi bước V1 này là transductive không nhãn. Nó không đồng nghĩa
target leakage trực tiếp, và không có ablation đủ để quy mức gain V3 riêng cho sửa scope này.

### G08 · Calibration đánh giá trên cùng OOF nhãn đã fit — giới hạn xác suất

**[Sự thật từ repo]** V3-src cell19 fit Platt trên `V3_RAW_OOF` và `y_all`, sau đó tính
logloss/Brier trên chính tập đó; hệ số dương được assert và AUC không đổi. V51-src cell5
có cùng nguyên tắc fit calibration bằng bank OOF. Nguồn: hai cell trên.

**[Kiến thức nền]** Các base có OOF chưa khiến calibration in-sample tự thành calibration
OOF. Để báo chất lượng xác suất ngoài fit cần cross-fit/holdout calibration phù hợp.

### G09 · Objective simplex không phải tối ưu AUC, chưa chứng minh lồi nghiêm ngặt

**[Sự thật từ repo]** V3-src cell17 tối ưu BCE có L2 bằng SLSQP, đồng thời fit scale và
intercept, sau đó scoring dùng weight và được calibrate sau. Ràng buộc weight là simplex.
Nguồn: V3-src cell17, `fit_simplex`, phần nested scoring; V51-src cell5.

**[Kiến thức nền]** Miền weight lồi chưa chứng minh objective đồng thời chứa tích scale×weight
là lồi nghiêm ngặt. Không dùng “bảo đảm tối ưu toàn cục” nếu thiếu chứng minh/điều kiện.

### G10 · Bootstrap và các fold thắng là bằng chứng có điều kiện

**[Sự thật từ repo]** Summary ghi **1.000** bootstrap, p **0,008**, CI delta khoảng
**[0,00004414; 0,00031557]**, cùng các fold V1/V3 đã fit. Nguồn: Summary.bootstrap_1000,
v1_folds, win_folds. **[Kiến thức nền]** Nó không bao gồm mọi thử nghiệm feature/model,
không thay một lần retrain protocol độc lập và không chứng minh private gain.

### G11 · Số 0,94843 trên ảnh chưa xác minh vai trò cột — cần thông tin từ chủ dự án

**[Sự thật từ repo]** Ảnh có tên `submission_v5_full_refit.csv`, hai giá trị **0,94843** và
**0,95123**, không có header. Public V5.1 **0,95123** có thêm nguồn text V6 notebook cell0;
**⚠️ KHÔNG TÌM THẤY header/export xác nhận 0,94843 là private** trong bằng chứng hiện có.
Nguồn: ảnh người dùng và `reports/V51_Model_Analysis_20261212.md`, phần kết quả.

Để giải: ảnh đầy đủ header hoặc lịch sử submission do chủ dự án xuất. Không truy cập Kaggle
trong lượt này và không yêu cầu tài khoản/token. Nội dung giải thích chính vẫn hoàn thành
được bằng cách để phần chưa xác minh có nhãn rõ.

### G12 · Mốc A/B và V7.3 là ba phép đánh giá khác nhau

**[Sự thật từ repo]** A là GM gốc, B là `sigmoid(0.8*logit(A)+0.2*logit(V5.1))`. V7.3 ghi
stack GM **0,95129101/0,95127991**, inner5 thắng **2/10** outer folds; đây không phải OOF B.
Nguồn: AGENTS; `version/Submit_V7/outputs/V7.3.zip::gm_inner_comparison/full/comparison_summary.json`.
**⚠️ KHÔNG TÌM THẤY matched OOF của hai thành phần dùng để xác nhận B** theo đúng protocol.
Không mang điểm stack V7.3 sang ô kết quả của blend B.

<a id="repro"></a>
## Tái lập, feature dimensions và artifact contract

### G13 · “Cache verified” ở V1 chỉ kiểm độ dài — chưa kiểm ID/fold/hash

**[Sự thật từ repo]** V1-src cell12 `is_cache_valid` chủ yếu so độ dài OOF/test. Output lưu
ở cells12/14/16 cho thấy đã load cache. Chưa có bằng chứng các con số đó sinh lại từ raw
scratch ngay trong lần chạy được lưu. Nguồn: V1-src các cell trên, stream output.

Giải pháp kiểm thuật toán: metadata gồm IDs, fold assignment, feature schema, package,
params và hash. Hash lịch sử giúp nhận diện file, chưa tự chứng minh cache đã fit đúng fold.

### G14 · V1 không cố định mọi RNG bằng outer seed

**[Sự thật từ repo]** V1-src cell12 tạo `TargetEncoder(smooth=50.0, cv=5)` mà không truyền
`random_state`. Outer seed **42** ở cell10 chưa kiểm soát RNG encoder này. V1 XGB cell16
dùng **90%** outer-train rows, fixed **3.000** rounds, không có validation early-stop ở fit đó.
Không mô tả nó như mô hình train toàn outer train chỉ vì có outer CV.
Nguồn: V1-src cells10,12,16.

### G15 · Run V3 từ raw chưa tự export input đủ cho V5.1 — ảnh hưởng cao

**[Sự thật từ repo]** V3-src cell7 register array trong RAM; cell21 xuất submission. Không
thấy lệnh export đầy đủ bank NPY, inner-margin NPZ và manifest mới mà V51-src cell5 đòi.
Bank lịch sử hiện có trong research_v3 ZIP đủ để chạy đường restore, nhưng raw-scratch
liền mạch cần một bước bridge. Nguồn: V3-src cells7,9,21; V51-src cell5; Lineage.frozen_manifest.

Điều đã kiểm: input bank lịch sử và margins được đối chiếu hash. Điều chưa làm: huấn luyện
lại bank, viết notebook bridge hoặc chạy Kaggle; không nhận các việc đó là hoàn thành.

### G16 · Cache thiếu margins làm đường GLM fallback khác đường nghiên cứu

**[Sự thật từ repo]** V3-src cell9 có nhánh khôi phục margins khi A3 đã cached mà inner cache
thiếu; nhánh ấy không tương đương tự động với toàn bộ đường nested margin ban đầu.
V5.1 pilot dùng margins lịch sử; các payload tương ứng được Lineage đối chiếu với V3.
Nguồn: V3-src cell9; V51-src cell11; Lineage, margin-cache comparison.

**[Suy luận]** Restore nên fail rõ khi contract không đủ thay vì âm thầm xem mọi fallback là
cùng experiment. Chưa có run paired đủ để định lượng khác biệt do fallback.

### G17 · Số cột GLM phụ thuộc tập category, không phải hằng số mọi subset

**[Sự thật từ repo]** Metadata V3 A3/A4 ghi **209/248** cột, trong khi smoke feature evidence
cho **208/247**. Nguồn:
`research_v3.zip::research_v3/checkpoints/A3_GLM_Bag5_meta.json` và
`A4_GLM_Lead2Slim_Bag5_meta.json`, `meta.n_cols`;
`outputs/v51_model_analysis_20261212/smoke_preprocessing_evidence.json`.
Code có one-hot theo category quan sát nên số chiều khác subset là khả dĩ; không coi smoke
dimension là cấu hình FULL cố định. Chưa có fitted encoder đầy đủ để kiểm từng tên cột FULL.

### G18 · Manifest gắn “auc” cạnh test array không tạo test AUC

**[Sự thật từ repo]** `v3_manifest_original.json` ghi metadata model cho cả OOF/test entries.
Không có nhãn test trong bank. **[Kiến thức nền]** Một trường `auc` lặp ở entry test có thể
là metadata OOF của model, không phải AUC tính được trên test. Nguồn: manifest.files và
Summary model scores. Khi trình bày, gọi rõ model OOF AUC.

### G19 · Prediction checkpoint khác fitted-model checkpoint

**[Sự thật từ repo]** Bank gồm NPY/NPZ prediction và JSON; nó chứng minh prediction lịch sử
có thể đọc/đối chiếu, không đủ để gọi `predict` cho giao dịch mới bất kỳ nếu không retrain
hoặc có fitted objects khác. Nguồn: danh sách ZIP research_v3 và Lineage.frozen_manifest.artifacts.
Không hứa triển khai online từ riêng submission/OOF bank.

<a id="branches"></a>
## Nhánh phụ, lịch sử cập nhật và đường dẫn cần sửa cách dẫn

### G20 · Báo cáo V5.3–V5.6 có số nhưng thiếu output ZIP gốc

**[Sự thật từ repo]** Có notebook và báo cáo
`C:/Users/ADMIN/Downloads/Bao_cao_tom_tat_V5_1_den_V5_6_S6E11.md`, nhưng không tìm thấy
ZIP output tương ứng trong `version/Submit_V5/Output/` đã kiểm. Các số ở [05](05_limitations_and_future.md)
được ghi là **theo báo cáo**, không nhận đã xác minh lại bằng OOF/ZIP.
Riêng V5.5 EBM thiếu `interpret` nên chưa chạy nhánh ấy; V6 có EBM thật.

**[Sự thật từ repo]** Current V5.6 cell0 nói cả hai nhánh dùng cùng **90%** outer train,
khác mô tả lịch sử về train **100%**. Chưa có source snapshot của run và ZIP gốc để chọn
được mô tả nào khớp chính xác run được báo. Cần chủ dự án cung cấp artifact của run đó.

### G21 · History ghi V6 p-value khác screening.csv

**[Sự thật từ repo]** Với residual_std, JSON/CSV output V6 ghi p
**0,4304316259292692**, khác con số khoảng **0,506** trong history. Có **9** nhãn completed
bao gồm baseline V3, nên số ứng viên mới là **8**, không phải tất cả đều mới.
Nguồn: `version/Submit_V6/outputs/v6.zip::s6e11_v6/run_k6_csins/screening.csv` và
`reports/experiment_history.md`, V6. Bộ tài liệu ưu tiên số đúng row trong CSV.

### G22 · Một số tên file summary trong tài liệu lịch sử không trùng member ZIP

**[Sự thật từ repo]** Dùng member đã mở thật sau đây khi tra, thay vì tìm tên summary theo trí nhớ:

| Nhánh | Member thực sự có trong archive |
|---|---|
| V4.1–V4.4 | `version/Submit_V4/outputs/V4.x.zip::full/V4.x/V4.x_screen.json` |
| V5.2 | `version/Submit_V5/Output/V5.2.zip::s6e11_v5/full/residual/pair_screen.json` |
| V7.2 | `version/Submit_V7/outputs/V7.2.zip::gm_full_refit/full/full_refit_summary.json` |
| V7.3 | `version/Submit_V7/outputs/V7.3.zip::gm_inner_comparison/full/comparison_summary.json` |

Đối chiếu: danh sách member ZIP và đọc JSON. Đây cũng là phần đính chính cách dẫn nếu một
nguồn cũ hoặc bản đồ Step1 nhắc tên tổng quát như `summary.json`/`ablation_summary.json`.
Không sửa ngược nguồn cũ; nguồn số cuối cùng ở bộ này là member thực có.

### G23 · Điểm NB37 cũ và mới thuộc các mốc báo cáo khác nhau

**[Sự thật từ repo]** Onboarding cũ có mức private tốt nhất **0,94882**; báo cáo cập nhật ghi
người dùng báo **0,94893 private /0,95240 public** cho phối C68/M. Nguồn:
`reports/onboarding/`, phần best snapshot; `reports/70_ML_Reports_Critical_Review_20261211.md`,
§§8,10 và phần đầu. Không suy SHA của submission mới từ việc text báo điểm mới.

**[Sự thật từ repo]** Một tên file chứa **0,94862** của M lịch sử không tự chứng minh
M_rebuilt có private ấy; không tìm thấy CSV lịch sử tương ứng đủ để xác nhận cùng byte.
Nguồn: report69 và report70, phần provenance. Đây là kết quả nhánh khác V5.1.

### G24 · NB44 mới nhất vẫn partial; autorun là thay scheduler

**[Sự thật từ repo]** Report71 có outer fold0 hoàn tất, **139.992** paired rows;
C68 **0,950261162012**, fixed50 **0,950570630716**. Report75 mới hơn nói fold1
`stage_complete=false`, M chưa có final query, paired coverage vẫn chỉ fold0.
Nguồn: `reports/71_NB44_Outer0_Results_20261212.txt`;
`reports/75_NB44_Fold1_Partial_20261212.md`.

**[Sự thật từ repo]** Report76 bàn autorun budget **25 giờ**; đó là cấu hình scheduler,
không phải bằng chứng model đã chạy xong trong từng ấy thời gian, không phải kiến trúc mới.
Nguồn: `reports/76_NB44_Autorun_Design_20261212.md` và Handoff tương ứng.

### G25 · Cơ chế sinh dữ liệu và giải thích nhân quả chưa được chứng minh

**[Sự thật từ repo]** Source dùng schema, key chữ số, spline và ghi chép giả thuyết về dữ liệu;
**⚠️ KHÔNG TÌM THẤY generator gốc chứng minh chính xác CTGAN hoặc cơ chế tổng hợp**.
Nguồn: V1-src phần Markdown/data; V3_RESEARCH_STATE_original.md, diagnostics.
**[Kiến thức nền]** Tăng AUC sau thêm feature không chứng minh feature đó gây fraud hay
đã tìm ra generator. Cần tài liệu bên phát hành hoặc thử nghiệm nhân quả phù hợp.

### G26 · Word là đầu ra có điều kiện, hiện không có pandoc

**[Sự thật từ repo]** Log kiểm môi trường của bộ tài liệu: `Get-Command pandoc -ErrorAction SilentlyContinue` không
tìm executable trong PATH của phiên làm việc; không tạo DOCX và không cài thêm package.
Markdown, PNG và ZIP vẫn là bộ bàn giao đầy đủ theo điều kiện trong prompt. Kết quả kiểm
lệnh được ghi trong [99](99_verification_log.md).

<a id="need"></a>
## Các bằng chứng bổ sung có thể giải quyết phần còn thiếu

| Cần bổ sung | Ai hoặc vật gì có thể giải | Mở khóa kết luận nào |
|---|---|---|
| Ảnh có header/lịch sử submission của file trên ảnh | Chủ dự án xuất từ lịch sử đã có | Xác nhận vai trò **0,94843**; chưa cần để giải thích thuật toán |
| OOF của full policy với query IDs/folds/recipe | Một run kiểm chứng trên Kaggle do chủ dự án tự chạy sau này | Đánh giá gain full refit bằng nhãn ngoài fit |
| ZIP + source snapshot các run V5.3–V5.6 | Bản lưu run của chủ dự án | Kiểm lại số, failure status và train-row scope |
| Export bridge từ raw V3 cùng schema/IDs/fold/hash | Code tái lập mới do chủ dự án phát triển | Nối raw-scratch với input contract V5.1 một cách kiểm được |
| Fitted encoders/models + environment lock | Artifact huấn luyện nguyên run | Tái tạo tên feature, predict X mới và đánh giá drift |
| Generator hoặc mô tả chính thức của dataset | Bên phát hành dữ liệu | Chứng minh cơ chế sinh, đơn vị và nghĩa các score |
| Output completed tiếp theo của NB44 | Run mới trong `runs/`, giữ query receipts | Mở rộng paired coverage; không gán partial thành kết quả cuối |

Những mục trên là danh sách thiếu bằng chứng, **không phải yêu cầu dừng bàn giao để xin xác
nhận**. Bộ tài liệu hiện tại hoàn chỉnh trong phạm vi nguồn đã có và giữ nhãn ở phần chưa chắc.
