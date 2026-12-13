# Từ điển A–Z để hiểu và trình bày dự án

Mục lục: [Quy ước](#rules) · [A–C](#ac) · [D–F](#df) · [G–L](#gl) ·
[M–O](#mo) · [P–R](#pr) · [S–Z](#sz).

Đọc cùng [mô hình](03_models.md) và [hỏi đáp](06_presentation_kit.md#qa).
Các định nghĩa là **[Kiến thức nền]**; cột “Trong dự án” là **[Sự thật từ repo]**, chỉ nơi
thuật ngữ/kỹ thuật xuất hiện, không mặc nhiên xác nhận có gain.
**[Suy luận]** Khi học để nói, nối các từ theo pipeline sẽ dễ nhớ hơn; thứ tự A–Z ở đây
được chọn để tra nhanh lúc cần kiểm một khái niệm cụ thể.

<a id="rules"></a>
## Quy ước và nguồn vị trí

V1/V3 bên dưới là notebook gốc ở `outputs/v3_to_v51_lineage_20261213/sources/`:
`V1_Frozen_original.ipynb`, `V3_Research_archived_as_V2_original.ipynb`.
V5.1 là `references/V5_01_Full_Refit.ipynb`. NBxx là notebook có số tương ứng trong
`notebooks/`; đường dẫn đầy đủ từng NB được giữ trong [bản đồ](00_version_map.md).
Cell đánh từ **0**, tính cả Markdown. Report69 là
`reports/69_NB37_Architecture_and_Results_20261211.md`.

Một tên do dự án đặt, như AtomicV2 hoặc LocalRisk, không phải một chuẩn thuật toán duy
nhất của ngành; phải đọc đúng source được chỉ. Các ký hiệu C, λ, α có thể khác nghĩa giữa
GLM, TE và các thư viện cây.

<a id="ac"></a>
## A–C

| Thuật ngữ | Giải thích dễ hiểu | Trong dự án và nguồn vị trí |
|---|---|---|
| Ablation | Bỏ hoặc thay đúng một thành phần rồi đo lại để kiểm đóng góp trong một hệ cụ thể; không suy đóng góp từ weight đơn lẻ. | V4.1–V4.4; `version/Submit_V4/outputs/V4.x.zip`, các `V4.x_screen.json` |
| Accuracy | Tỷ lệ dự đoán đúng sau khi chọn ngưỡng; dễ gây hiểu lầm nếu nhãn dương hiếm. | Core dùng ROC-AUC thay cho báo accuracy chính; V1 cell20, V3 cell17 |
| AdamW | Bộ cập nhật tham số bằng gradient, có weight decay tách khỏi bước thích nghi; thường dùng cho mạng neural. | ResMLP NB04, DCNv2 NB07, phần training |
| Anchor | Mốc dự đoán đã cố định để so ứng viên; một delta chỉ có nghĩa khi biết mốc nào. | GM A và blend B trong `AGENTS.md`; C68/M có mốc khác ở report69 |
| AP / Average Precision | Tóm tắt precision khi thu hồi dần các hàng dương; nhạy với tỷ lệ nhãn dương và không đồng nhất với ROC-AUC. | V3 cell19 gọi average_precision_score |
| Atomic / AtomicV2 | Tên nhóm đặc trưng của repo khai thác cấu trúc chữ số và quan hệ điều kiện của giá trị; không phải một estimator chuẩn tên Atomic. | Nhánh sau GLM champion, NB20–28; report69 phần M features |
| AUC | Diện tích dưới đường ROC; có thể hiểu bằng xác suất xếp dương cao hơn âm, tính nửa điểm khi hòa. | V1 cell20, V3 cell17; [ví dụ](01_overview.md#task) |
| AUX | Bài toán học phụ, chẳng hạn dự đoán một biến đầu vào từ ngữ cảnh rồi lấy phần bất thường làm feature. | C68/M; report69, các phần AUX và surprise |
| Bagging | Phối nhiều lần fit để giảm nhạy với một mẫu hoặc một nguồn ngẫu nhiên; dùng từ này trong repo đôi lúc bao gồm multi-seed mà không bootstrap hàng. | Tên A3_GLM_Bag5 ở V3 cells2,9; cần xem code thực thay vì suy từ tên |
| Base model | Mô hình tầng đầu nhận feature và tạo score, trước tầng meta. | Bank V3 cells9–15 |
| BCE / Binary Cross-Entropy | Loss phạt xác suất sai, đặc biệt phạt dự đoán rất tự tin nhưng sai; cũng gọi binary logloss. | V3 simplex optimizer cell17 |
| Binning | Gom giá trị liên tục vào khoảng hoặc mức; ranh giới học từ dữ liệu phải được fit đúng scope. | V3 cell11, EBM ở V6/NB37 |
| Blending | Phối nhiều vector dự đoán theo một quy tắc, có thể cố định hoặc được học. | V1 cell20; mốc B trong AGENTS |
| Bootstrap | Lấy mẫu lại để mô tả bất định của đại lượng đang kiểm; prediction bootstrap không bao trùm mọi bất định của quá trình nghiên cứu. | V1 cell20; V3 cell17; Summary.bootstrap_1000 |
| Brier score | Trung bình bình phương sai số xác suất; kiểm chất lượng xác suất, khác đánh giá riêng thứ tự. | V3 cell19 |
| B-spline | Các hàm cơ sở cong cục bộ để mô hình tuyến tính biểu diễn quan hệ phi tuyến; API cubic B-spline không tự có điều kiện biên natural spline. | V1 cell6; V3 cell9; V5.1 cell8 |
| C | Trong logistic regression của scikit-learn, C là nghịch đảo độ mạnh regularization: C nhỏ thường phạt mạnh hơn. | V1 cell12; V3 cell9; Platt V3 cell19 |
| Calibration | Hiệu chỉnh thang score thành xác suất phù hợp hơn; cần nhãn ngoài fit nếu muốn đo chất lượng hiệu chỉnh không thiên lệch. | Platt V3 cell19; V5.1 cell5 |
| CatBoost | Họ boosting cây hỗ trợ biến phân loại; xử lý cụ thể còn phụ thuộc params và kiểu dữ liệu đưa vào. | D1/D2 V3 cell15, V5.1 cell10; nhánh NB03/NB14 |
| Checkpoint | Trạng thái trung gian để dùng lại hoặc tiếp tục công việc; trong repo có checkpoint là array dự đoán chứ không phải model có thể predict X mới. | research_v3/checkpoints; V5.1 cell5 |
| Class imbalance | Hai lớp có số lượng rất khác nhau; cần metric phù hợp, không tự đồng nghĩa phải dùng SMOTE hoặc class weights. | `data/train.csv`; hồ sơ trong [02](02_data.md#profile) |
| Coefficient | Hệ số trên các cột đã biến đổi; không tự diễn giải là quan hệ nhân quả của biến gốc. | GLM V1 cell12, V3 cell9; meta C68/M ở report69 |
| Cross-fitting | Luân phiên fit trên phần này và tạo đầu ra cho phần được giữ ngoài; phải nói rõ áp dụng ở tầng nào. | TE/GLM margins V3 cell9, meta V3 cell17 |
| CV / Cross-validation | Chia dữ liệu thành các lượt train/validation để đánh giá; “CV” chưa đủ nếu không nêu splitter, fold và phạm vi fit. | V1 cell10, V3 cells2,4 |
| CV→full shift | Tên mô tả việc score từ fit theo fold và fit toàn train có thể khác thang/phân phối, không tự khẳng định đã gây giảm private. | V5.1 cell12 dùng OOF V3 cùng full-test mới; [05](05_limitations_and_future.md) |

<a id="df"></a>
## D–F

| Thuật ngữ | Giải thích dễ hiểu | Trong dự án và nguồn vị trí |
|---|---|---|
| DCNv2 | Deep & Cross Network: nhánh cross tạo tương tác, nhánh deep học tổ hợp phi tuyến; không phải chính mạng RealMLP của M. | NB07, phần model và FULL config cell1 |
| Delta anchoring | Học một correction quanh một anchor cố định rồi giới hạn mức thay đổi; tính “an toàn” vẫn cần validation. | NB14/NB15; [03](03_models.md) mục orthogonal |
| Density | Mức tập trung dữ liệu quanh giá trị/ngữ cảnh; phải phân biệt count theo key và mật độ lân cận. | NB12 RobustDensity; experiment_history mục NB12 |
| Digit feature | Feature lấy từ chữ số, phần nguyên/thập phân hoặc đầu số; cần quy tắc ép kiểu/làm tròn rõ để tránh sai do float. | V1 cell6; V3 cell6; Atomic/M ở report69 |
| Diversity | Các mô hình khác cách sai; tương quan thấp có thể là dấu hiệu nhưng chưa đủ để bảo đảm blend có ích. | Ma trận OOF V3; Summary.spearman_corr_matrix |
| Dropout | Tạm bỏ ngẫu nhiên một phần activation khi train để giảm phụ thuộc vào một đường truyền; predict dùng quy tắc đã định. | NB04 ResMLP, NB07 DCNv2 |
| Early stopping | Dừng khi metric validation không cải thiện theo quy tắc; validation đã dùng để chọn vòng không còn là nhãn hoàn toàn chưa đụng tới. | B6/C2/D2 V3 cells11,13,15; pilot V5.1 cell11 |
| EBM | Explainable Boosting Machine: cộng các hàm theo từng biến và một số tương tác, có thể xem hình dạng từng thành phần. | V6, NB37/NB42/NB43; NB37 source embedded và report69 |
| Empirical Bayes / smoothing | Kéo thống kê của nhóm ít quan sát về mức nền; giảm cực đoan do ít dữ liệu, không xóa được mọi bias. | TE alpha V1 cell8, V3 cell6; DistEB NB08 |
| Ensemble | Tên chung cho hệ phối nhiều mô hình; số thành viên không bằng số nguồn thông tin độc lập. | V1 cell20, V3 cell17, C68/M ở report69 |
| ExtraTrees | Rừng cây có split ngẫu nhiên rồi trung bình; khác với boosting sửa loss qua từng cây. | V5.5 source cell0; kết quả chỉ có báo cáo ngoài workspace, xem [08](08_inconsistencies_and_gaps.md) |
| Feature engineering | Tạo biểu diễn đầu vào từ dữ liệu có sẵn; hữu ích hay không phải đo ở đúng protocol và đúng ensemble. | V1 cell6; V3 cells6,9,11; NB12–28 |
| Fixed rounds | Khóa số vòng train trước khi fit một mô hình, thay vì dừng theo validation trong lần fit đó. | V1 XGB cell16; V5.1 cells11–12 |
| Focal loss | Tăng tương đối sự chú ý vào mẫu khó theo xác suất hiện tại; không tự là AUC loss. | NB08 BetaFocal, NB14 focal LGB |
| Fold | Một phần dữ liệu luân phiên được giữ ngoài; inner fold và outer fold có nhiệm vụ khác nhau. | V1 cell10; nested margins V3 cell9 |
| Fourier features | Biến đổi qua sin/cos ở các tần số để mạng biểu diễn dao động hoặc quan hệ nhiều mức; không tự chứng minh dữ liệu thật có chu kỳ đó. | NB07 PeriodicFourier_DCNv2 |
| Frequency encoding | Mã hóa mức phổ biến của giá trị/nhóm từ X, khác TE dùng y; vẫn cần xác định tập dùng để đếm. | V1 cell12; V3 cells9,11 |
| Full refit | Fit lại recipe trên toàn train để tạo dự đoán dữ liệu mới; lần fit này không tự tạo OOF cho các hàng train đã học. | V5.1 cell12; V7.2 là hệ GM riêng |

<a id="gl"></a>
## G–L

| Thuật ngữ | Giải thích dễ hiểu | Trong dự án và nguồn vị trí |
|---|---|---|
| Gate | Điều kiện quyết định giữ ứng viên; pooled gain có thể vẫn không qua gate về stability, chi phí hoặc nhiều phép thử. | V4 screens, V6 screening.csv; NB15 selector |
| GBDT | Gradient Boosted Decision Trees: nối tiếp các cây để cải thiện loss hiện tại. | LightGBM/XGBoost/CatBoost trong V1/V3/V5.1 |
| GLM | Generalized Linear Model: tuyến tính trên thang liên kết; ở core là logistic regression với feature đã biến đổi. | V1 cell12; V3 cell9; V5.1 cell8 |
| Gradient/Hessian | Đạo hàm bậc một/bậc hai của loss, cho biết hướng và độ cong để cập nhật; trong boosting được dùng để học cây sửa lỗi. | XGB/LGB core; custom loss NB06/NB08 |
| HistGradientBoosting | Boosting dùng histogram; một estimator riêng của scikit-learn, không phải tên khác của LightGBM. | D3 nghiên cứu V3, V3_RESEARCH_STATE_original.md; surrogate ở một số NB |
| Holm correction | Hiệu chỉnh kiểm định nhiều ứng viên theo thứ tự p-value nhằm kiểm soát xác suất có ít nhất một false positive trong họ kiểm định đã xác định. | NB15 PrivateSafe_Selector, phần Holm stepdown |
| Holdout / outer-held | Nhãn được giữ ngoài phạm vi fit đang đánh giá; phải kiểm cả preprocessing, base và meta có thực sự không dùng nhãn đó. | NB38/NB39/NB44; reports/65_NB44_Validation_Design_20261210.txt |
| ID alignment | Ghép đúng dự đoán theo khóa dòng, không chỉ theo vị trí hoặc độ dài array; sai ID có thể làm toàn phép so vô nghĩa. | AGENTS, notebooks/00; Lineage đối chiếu CSV |
| Inductive preprocessing | Fit biến đổi chỉ trên train được phép rồi apply dữ liệu mới; khác với việc nhìn phân phối toàn query trước fit. | V3 GLM fit_rows cell9; đối chiếu spline V1 cell6 |
| Inner/outer CV | Inner dùng để học/chọn bên trong outer train; outer-held đánh giá quy trình đã khóa. | Margins V3 cell9; V7.3 GM inner comparison là hệ riêng |
| Interaction | Tác động phối hợp của các biến mà tổng các tác động riêng chưa mô tả đủ; thêm interaction vẫn có thể làm metric kém đi. | A4 V3 cell9; V4.3; EBM M ở report69 |
| Knot | Điểm chia miền của spline; số knot và cách chọn ảnh hưởng độ linh hoạt. | Spline V1 cell6, V3 cell9 |
| Kernel | Hàm đo tương đồng giữa mẫu để học quan hệ phi tuyến; phải chọn thang khoảng cách phù hợp. | NB09 Nystroem_KernelGLM |
| LB / Leaderboard | Bảng điểm từ nhãn test ẩn; nhiều lần nhìn LB có thể biến nó thành dữ liệu dùng để chọn mô hình. | README V1/V3; V6 cell0 ghi public V5.1 |
| Leakage | Thông tin ngoài phạm vi được phép lọt vào fit, chọn cấu hình hoặc đánh giá; không chỉ là đưa cột y trực tiếp vào X. | V1 cell6, V3 cell17 và các phân biệt ở [02](02_data.md#fold) |
| Learning rate | Mức mỗi bước/cây mới được cộng vào mô hình; đổi nó thường phải xét cùng số vòng và điều chuẩn. | Params V1 cells14,16; V3 cells11,13,15 |
| LightGBM | Thư viện GBDT dựa histogram; các model có cùng tên thư viện vẫn có thể khác features, offset và policy fit. | B2/B3/B5/B6 V3 cell11; V5.1 cell10 |
| LocalRisk | Tên các feature rủi ro địa phương theo ngữ cảnh của repo; nếu dùng nhãn phải fit trong scope được phép. | NB24–28; reports/24_Local_Target_Risk_plan.md và reports/27_OffsetXGB_FULL_results_20261201.md |
| Logit / log-odds | `log(p/(1-p))`, đổi xác suất sang thang số thực; phải clip ở biên khi lấy log. | V3 cell7 to_logit; V5.1 cell5 |
| Logloss | Loss xác suất của bài toán phân lớp; có thể cải thiện mà AUC không tăng vì hai metric hỏi khác nhau. | V3 cell19; BCE optimizer cell17 |
| L1/L2 regularization | Phạt độ lớn hệ số; L2 kéo hệ số nhỏ lại, L1 có thể tạo hệ số bằng không; không phải mọi “penalty” trong repo đều cùng estimator. | GLM V1/V3; smoother NB19; meta V3 cell17 |

<a id="mo"></a>
## M–O

| Thuật ngữ | Giải thích dễ hiểu | Trong dự án và nguồn vị trí |
|---|---|---|
| Margin / offset | Điểm nền trước sigmoid, thường trên log-odds; cây có thể học correction quanh nền đó. | A3 margins V3 cell9, B6/C2/D2 cells11,13,15; V5.1 cell10 |
| Meta-model | Mô hình nhận dự đoán của các mô hình khác làm input; vẫn cần dữ liệu ngoài fit để đánh giá nó. | Simplex V3 cell17; residual decomposition C68/M ở report69 |
| MLP / ResMLP | Mạng nhiều lớp với các phép biến đổi phi tuyến; ResMLP có đường cộng tắt giữa các tầng/khối. | NB04; không hiện diện trong bank canonical V3 |
| Monotonic transform | Phép đổi tăng nghiêm ngặt giữ thứ tự và tie của cùng score trong số học lý tưởng; không tự làm AUC tăng. | Platt V3 cell19, V5.1 cell5 |
| Multi-seed | Train nhiều fit với seed khác nhau rồi phối; không làm số hàng dữ liệu tăng. | V1 XGB cell16; V3 seed bank cell2 |
| Nested validation | Đánh giá outer-held cho cả quá trình học/chọn bên trong outer train; không tự đạt được chỉ vì có hai vòng lặp fold. | Phân biệt với fixed-bank meta V3 cell17; NB44 validation design |
| Nystroem | Xấp xỉ kernel bằng các landmark để giảm chi phí so với kernel đầy đủ; số landmark là một mức đánh đổi. | NB09, KERNEL_GLM_PARAMS cell1 |
| Objective | Hàm mục tiêu trong lúc học, khác metric báo cáo sau khi học; BCE không phải ROC-AUC. | V3 fit_simplex cell17; ranking/focal ở V5.4/NB06/NB08 |
| One-hot encoding | Tạo cờ cho từng mức category để tránh giả sử mã category là số có thứ tự. | GLM V1 cell12, V3 cell9 |
| OOF / Out-of-fold | Dự đoán cho hàng train từ fit base không học hàng đó; chất lượng của cả OOF còn phụ thuộc scope preprocessing và lựa chọn đã thực hiện. | V1 cells12–16, V3 cells9–17 |
| Orthogonal / orthogonalization | Trong toán, trực giao hóa tách phần trùng theo một phép chiếu cụ thể; trong tên NB14, orthogonal chủ yếu là ý định tìm nhánh bổ sung. Chưa thấy bằng chứng tên notebook ấy bảo đảm trực giao toán học hoặc độc lập sai số. | NB14 Orthogonal_CatBoost_FocalLGB; [03](03_models.md) mục orthogonal |
| Outer bag | Lần fit ensemble nội bộ của EBM, khác outer CV fold đánh giá hệ thống; cần phân biệt khi đọc tham số. | EBM V5.5/V6/M, report69 |
| Overfitting | Học/chọn quá sát dữ liệu đã xem nên chất lượng trên dữ liệu mới kém hơn kỳ vọng; overfit public là nguy cơ phương pháp, không chẩn đoán tự động từ một con số. | [05](05_limitations_and_future.md), V3 selection cell17 |

<a id="pr"></a>
## P–R

| Thuật ngữ | Giải thích dễ hiểu | Trong dự án và nguồn vị trí |
|---|---|---|
| Paired comparison | So hai vector trên cùng hàng/fold để chênh lệch ít bị nhiễu do đổi tập kiểm tra. | V1/V3 Summary fold vectors; V7.3 paired comparison |
| Peakiness | Độ tập trung nhọn tại một giá trị so với vùng/ngữ cảnh xung quanh, không đơn giản bằng frequency tuyệt đối. | NB13 FEv2_Peakiness_Stealth |
| Pilot | Một lần chạy thăm dò để ước lượng tham số như số vòng; số lấy từ pilot là policy heuristic nếu chưa được validation riêng. | V5.1 cell11, rounds_5fold.csv |
| Platt scaling | Fit hồi quy logistic một chiều lên score để hiệu chỉnh xác suất; cần hệ số dương nếu muốn bảo toàn chiều xếp hạng. | V3 cell19, V5.1 cell5 |
| Pooled AUC | Tính AUC trên toàn bộ vector OOF ghép lại; không bằng trung bình AUC từng fold nói chung. | Summary.final_oof_auc và win_folds |
| Prior | Tỷ lệ nhãn dương nền; TE nhóm hiếm có thể được kéo về prior. | V1 cell8; V3 cell6 |
| Private LB | Điểm từ phần nhãn test ẩn dùng cho đánh giá cuối; không được suy tên cột private từ một ảnh bị cắt header. | Ảnh submission V5.1 và reports/V51_Model_Analysis_20261212.md |
| Public LB | Điểm từ phần nhãn test ẩn công khai trong quá trình thi; không có nhãn từng dòng để tự tạo OOF hoặc paired test. | README V1/V3; V6 cell0 |
| Quantile transform | Biến giá trị theo vị trí trong phân phối; cần fit từ phần dữ liệu cho phép và xử lý các điểm ngoài miền. | RankGauss NB04; spline quantile V3 cell9 |
| Rank blend | Phối rank của các vector, giảm phụ thuộc thang score nhưng không tự cho xác suất đã chuẩn. | V1 cells20,24 |
| Ranking loss | Loss đặt ưu tiên cho thứ tự theo cặp/nhóm, khác loss xác suất theo hàng. | V5.4 source; NB06 GlobalAUC_XGB |
| RBF | Radial Basis Function, thường giảm theo bình phương khoảng cách; thang gamma quyết định độ cục bộ. | NB09 Nystroem kernels |
| RealMLP | Pipeline neural cho tabular với preprocessing/parameterization riêng; không phải mọi MLP trong repo đều là RealMLP. | F04c của M, NB37 source và report69 |
| Regularization | Hạn chế độ linh hoạt hoặc phạt tham số để giảm độ nhạy với dữ liệu đã thấy; mạnh hơn chưa chắc tốt hơn. | GLM/tree/meta; NB19 penalty ablation |
| Reproducibility | Có thể chạy lại đúng quy trình và kiểm được artifact, với source, input, environment và RNG rõ; checksum prediction chỉ xác nhận file đó. | Lineage; cache V1 cell12; contract V5.1 cell5 |
| Residual decomposition | Tách score thành nền và phần sửa; tầng meta có thể học mỗi phần với mức co khác nhau. | C68/M report69; khác simplex canonical V3 |
| Ridge | Hồi quy squared error có L2; trong repo có thể dùng cho bài toán AUX, không đồng nghĩa GLM fraud chính. | C68 behavioral surprise; report69 |
| ROC | Đường so tỷ lệ phát hiện dương với tỷ lệ báo nhầm âm khi thay ngưỡng. | ROC-AUC core; giải thích tại [01](01_overview.md#task) |
| Runtime budget | Giới hạn thời gian/chế độ chạy; hết budget chưa đồng nghĩa model hoàn thành hay đã có kết quả âm. | NB44 partial và autorun; reports/75 và reports/76 |

<a id="sz"></a>
## S–Z

| Thuật ngữ | Giải thích dễ hiểu | Trong dự án và nguồn vị trí |
|---|---|---|
| Seed | Trạng thái khởi tạo cho một bộ sinh ngẫu nhiên; phải xác định splitter/estimator nào nhận nó. | V1 outer seed cell10; TargetEncoder V1 cell12 không truyền random_state |
| Selector | Quy tắc giữ/bỏ ứng viên dựa vào prediction và tiêu chí định trước; bản thân chọn nhiều lần cũng có thể gây bias. | NB15 PostStack selector |
| SHA-256 | Mã băm kiểm tra file có cùng byte; khác hash có thể chỉ do định dạng CSV, cần so thêm ID và giá trị. | Lineage; gm_test/v51_refit_test pin trong AGENTS |
| Shift | Thay đổi phân phối giữa phạm vi train và query; xem phân phối X không tự chứng minh thay đổi quan hệ y theo X. | V5.1 CV→full; density/shift features NB12–13 |
| Sigmoid | `1/(1+exp(-z))`, đổi logit sang miền xác suất; clipping/saturation có thể làm mất chi tiết trong số học hữu hạn. | GLM và final output V3/V5.1 |
| Simplex | Miền các weight không âm, tổng bằng một; miền weight lồi không chứng minh toàn objective đồng thời scale×weight là lồi nghiêm ngặt. | V3 fit_simplex cell17; V5.1 cell5 |
| SMOTE | Tạo mẫu dương tổng hợp trong feature space để resample; không thấy được dùng trong fit canonical, không nên thêm vào lời kể. | Kiểm params V1/V3/V5.1; [02](02_data.md#profile) |
| Smoothing | Làm thống kê/đường dự đoán bớt gồ ghề; TE smoothing và spline penalty là các cơ chế khác nhau. | V1 TE cell8; smoother NB19 |
| Spearman correlation | Tương quan giữa các rank; mô tả mức giống thứ tự của hai vector, không thay cho AUC hay kiểm định gain. | Summary.spearman_corr_matrix; hình tính lại từ NPY |
| Spline | Cách ghép các đa thức qua knots để tạo đường cong; fit knots cũng là bước học từ X cần kiểm scope. | V1 cell6, V3 cell9 |
| Stacking | Học cách phối từ score của mô hình khác; dùng prediction in-sample có thể làm meta thấy tín hiệu lạc quan. | V3 meta cell17; C68/M report69 |
| Standardization | Trừ mean và chia độ lệch chuẩn để đặt cột lên thang so được; thống kê phải fit trong phần train của bước tương ứng. | GLM preprocess V3 cell9; meta V3 cell17 |
| StratifiedKFold | Chia fold có cố giữ tỷ lệ nhãn; không giải quyết được mọi phụ thuộc thời gian/khách hàng nếu dữ liệu có chúng. | V1 cell10, V3 cells2,4 |
| Subsampling | Chỉ dùng một phần hàng/cột ở một bước fit; sampling outer-train và sampling mỗi cây là hai tầng khác nhau. | V1 XGB cell16; V3 B6/C2 cells11,13 |
| Surrogate | Mô hình thay thế để kiểm nhánh kỹ thuật khi model thật/dependency chưa chạy; kết quả surrogate không chứng minh chất lượng FULL của model gốc. | Một số NB smoke; [bản đồ](00_version_map.md) ghi phạm vi |
| SWA | Stochastic Weight Averaging: trung bình trọng số ở nhiều mốc train mạng để giảm nhạy một checkpoint; khác trung bình prediction của nhiều model. | NB04/NB07, tail SWA config |
| TabM | Họ mạng tabular có cơ chế ensemble hiệu quả qua tham số chia sẻ; không đồng nhất với RealMLP. | Nhánh enh_res_tabm16 của C68; report69 |
| Target encoding / TE | Thay một nhóm bằng thống kê nhãn có smoothing; cần OOF/cross-fit để tránh tự dùng nhãn hàng đó tạo feature của chính nó. | V1 cells8,12; V3 cells6,9,11 |
| Tensor spline | Feature tương tác từ tích các basis spline; số chiều và regularization quyết định độ linh hoạt. | GLM champion, smoother, NB19; reports/19 |
| Transductive | Cho phép nhìn X của query khi học một phần biểu diễn; không đồng nghĩa dùng nhãn query, nhưng khác giao thức fit chỉ trên train. | V1 spline cell6 ghép train+test |
| Validation | Dữ liệu giữ ngoài một bước fit để đo/chọn; một tập dùng nhiều lần để chọn không còn là kiểm tra cuối hoàn toàn mới. | Core outer/inner CV, meta selection V3 cell17 |
| Variance | Mức nhạy của kết quả khi dữ liệu/ngẫu nhiên thay đổi; nhiều seed có thể giảm một phần chứ không tạo thêm tín hiệu thật. | Multi-seed V3; fold variation trong Summary |
| Weight decay | Cơ chế kéo tham số mạng nhỏ lại trong cập nhật optimizer; không đồng nghĩa mọi giá trị L2 ở mô hình khác. | NB04/NB07 |
| XGBoost | Thư viện GBDT dùng thông tin gradient/Hessian và regularization; base_margin cho phép nhận score nền ngoài. | V1 cell16; C0/C2 V3 cell13; V5.1 cell10 |
| Zero leakage | Một khẳng định rất mạnh; muốn dùng phải kiểm mọi phạm vi fit, selection và artifact, không chỉ nhìn tên hàm hay dòng print. | Một số lời mô tả V1/V3 cần giới hạn lại; [08](08_inconsistencies_and_gaps.md) |

Nếu gặp từ có nhiều cách dùng, tra source của **đúng nhánh** trong [00](00_version_map.md),
rồi xem cách diễn giải ở [03](03_models.md). Không mang cấu hình M/C68 sang giải thích V5.1.
