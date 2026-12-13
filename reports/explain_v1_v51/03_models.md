# Cơ chế mô hình và kỹ thuật trong toàn dự án

Mục lục: [Cách đọc](#read) · [GLM](#glm) · [GBDT và ba thư viện](#gbdt) ·
[EBM và cây bổ sung](#other-trees) · [Các mạng neural](#neural) · [Kernel](#kernel) ·
[Các feature/learner phụ](#features) · [Loss và offset](#loss) · [Ensemble và selector](#ensemble).

Đi từ [dữ liệu](02_data.md) tới [từng phiên bản](04_version_by_version.md); dùng
[từ điển](07_glossary.md) cho thuật ngữ và [bản đồ](00_version_map.md) để biết một kỹ thuật có
thật sự nằm trong V5.1 hay chỉ xuất hiện ở nhánh nghiên cứu khác.

<a id="read"></a>
## Cách đọc catalogue

**[Kiến thức nền]** Mô hình là hàm học từ feature để dự đoán target. Feature engineering là
cách biểu diễn input, loss là mục tiêu học, regularization là hạn chế độ phức tạp, ensemble
là kết hợp prediction. Một notebook có thể dùng cả bốn thứ; không nên gọi tất cả là các “model”.

**[Sự thật từ repo]** Luồng V1/V3/V5.1 dùng GLM và các cây, không có neural network.
RealMLP/TabM/ResMLP/DCNv2 xuất hiện ở các họ khác. Các import HistGradientBoosting/MLP ở
smoke có thể là surrogate, tức thuật toán thay thế để kiểm nhánh kỹ thuật; PASS surrogate
không chứng minh thuật toán FULL đã chạy. (Nguồn: V1 cells12–16; V3 cells9–17; V5.1 cell12;
`notebooks/04_GM8_RankGauss_ResMLP.ipynb`, các nhánh smoke; [bản đồ](00_version_map.md), §5.)

**[Kiến thức nền]** GLM là generalized linear model, ở đây chủ yếu hồi quy logistic; GBDT là
boosting cây theo gradient; MLP là mạng fully connected nhiều lớp. OOF là dự đoán ngoài fold
fit base; meta-model là tầng học từ score các mô hình khác. Các tên thư viện được giải thích
ngay ở từng mục. Bảng chung dưới đây giải thích params để các cấu hình sau không thành danh
sách con số khó nhớ.

| Nhóm tham số | Nó điều khiển gì? | Vì sao có thể cần điều chỉnh? — [Kiến thức nền] |
|---|---|---|
| C / lambda / reg_lambda / l2_leaf_reg | Mức phạt hệ số/giá trị lá; C là nghịch đảo sức phạt trong logistic | Co mô hình giúp giảm nhạy với mẫu hiếm, nhưng quá mạnh có thể bỏ tín hiệu |
| max_depth / num_leaves / max_leaves | Mức phức tạp của luật phân nhánh | Tăng cho phép nhiều tương tác hơn, đồng thời tăng khả năng học nhiễu |
| min_child_samples / min_child_weight | Lượng mẫu hoặc Hessian tối thiểu được phép hỗ trợ một lá | Lá quá ít hỗ trợ dễ tạo correction cực đoan |
| learning_rate + rounds / iterations | Mức mỗi cập nhật và tổng số cập nhật | Phải xét cùng nhau, không suy mô hình mạnh hơn chỉ vì nhiều vòng |
| subsample / colsample / feature_fraction | Mức lấy mẫu hàng/cột ở các bước cây | Tạo ngẫu nhiên và giảm phụ thuộc một nhóm quan sát; hiệu lực cụ thể còn phụ thuộc flags khác của thư viện |
| hidden_dim / rank / heads | Kích thước biểu diễn, hạng tương tác, số thành viên chia sẻ của mạng | Là đánh đổi độ linh hoạt, bộ nhớ và tính toán |
| batch_size / epochs / lr | Số hàng mỗi cập nhật, số lượt qua dữ liệu, độ dài bước học mạng | Cùng quyết định lượng và nhiễu của quá trình tối ưu |
| dropout / weight_decay | Điều chuẩn activation và tham số mạng | Giảm việc quá dựa vào một biểu diễn; không tự bảo đảm tổng quát hóa |
| max_iter / tol | Budget và tiêu chuẩn hội tụ của solver | Chưa hội tụ khác với model kém; tăng budget không đảm bảo AUC tăng |
| knots / bins / interactions | Độ phân giải và số quan hệ được biểu diễn | Tăng độ phân giải cần thêm dữ liệu hỗ trợ và điều chuẩn |

**[Suy luận]** Nếu source không ghi một ablation chọn giá trị cụ thể, các giải thích trên chỉ
cho biết vai trò tham số, không chứng minh vì sao đúng con số đó là tốt nhất.

<a id="glm"></a>
## GLM/logistic regression, spline và regularization

**Trực giác — [Kiến thức nền].** Một người đánh giá bắt đầu từ mức rủi ro chung rồi cộng điểm
cho từng dấu hiệu. Một dấu hiệu có thể tăng hoặc giảm điểm. Logistic regression học các trọng
số ấy từ dữ liệu thay vì đặt bằng tay. Spline và encoding làm các dấu hiệu đủ phong phú để
người chấm không phải dùng một quan hệ tuyến tính thô cho mọi con số.

**Cơ chế — [Kiến thức nền].** Với các feature đã biến đổi φ(x), `z=b+Σβjφj(x)`,
`p=1/(1+exp(-z))`. Học β để giảm binary cross-entropy (BCE/logloss), cộng phạt hệ số.
C là nghịch đảo sức regularization trong cùng cấu hình estimator; C nhỏ thường phạt mạnh hơn.
Spline biểu diễn đường cong bằng nhiều basis cục bộ, one-hot biểu diễn category bằng cờ;
GLM vẫn tuyến tính theo β dù quan hệ với x gốc có thể cong.

**Cấu hình — [Sự thật từ repo].**

| Nơi dùng | Cấu hình thực tế và ý nghĩa |
|---|---|
| V1 | `LogisticRegression(C=1, max_iter=500)`; spline MRS `n_knots=7,degree=3,extrapolation='linear',include_bias=False`. (Nguồn: V1 notebook gốc cells6,12.) |
| V3 A3 | Variant A1, C=1, lbfgs, max_iter600, tol1e-4; dual spline và TE. (Nguồn: V3 notebook cells9; V5.1 cell8.) |
| V3 A4 | C=0,5 cùng solver, thêm digit/tương tác; không thay A3 làm offset ở bản cuối. (Nguồn: V3 cell9; manifest `members`.) |
| GM | Sparse GLM theo digit-trie và dense TE GLM là hai nhánh khác nhau. (Nguồn: `references/S6E11_Grandmaster.ipynb`, cells0,5,9.) |
| M trong NB37 | F01e dùng C=0,05, Newton–Cholesky, cung cấp offset; không là cột meta CORE4 riêng. (Nguồn: NB37 cell6 → ORIGINAL_CELLS[9]; `reports/69_NB37_Architecture_and_Results_20261211.md`, §4.) |

**Điểm mạnh/yếu — [Sự thật từ repo].** A3 OOF **0,9505778**, A4 **0,9506289** trong metadata
V3, còn V1 GLM **0,9504425** trong README. (Nguồn: `research_v3.zip::research_v3/checkpoints/A3_GLM_Bag5_meta.json`,
`A4_GLM_Lead2Slim_Bag5_meta.json`; `V1_README_original.md`, §2.) Đây là các cấu hình khác nhau,
không cô lập riêng một feature. V4.4 thay offset A3 bằng A4 làm ensemble giảm từ **0,95107708**
xuống **0,95105158**. (Nguồn: `version/Submit_V4/outputs/V4.4.zip::full/V4.4/V4.4_screen.json`.)
**[Suy luận]** Nền cộng quá mạnh/khác thang có thể làm cây residual học khác; gain A4 độc lập
không đảm bảo gain A4 ở vai trò offset.

**Vai trò.** V1 là thành viên rank blend; V3/V5.1 có A3 và A4, A3 còn làm nền cây offset.
**[Kiến thức nền]** Đọc coefficient của một feature đã scale/TE không giống diễn giải tác động
nhân quả của biến nghiệp vụ gốc. Tên “Natural Cubic Spline” trong markdown V1 cần thận trọng:
code thực sự gọi `SplineTransformer`, không thiết lập một estimator natural-spline riêng.
(Nguồn: V1 cell6.)

<a id="gbdt"></a>
## GBDT: nguyên lý chung trước khi phân biệt thư viện

**Trực giác — [Kiến thức nền].** Một cây hỏi vài câu như “score cao hơn ngưỡng?” rồi gán một
điểm cho lá. Sau cây đầu, cây sau tập trung sửa phần dự đoán còn chưa tốt. Cả nhóm cây cộng
điểm qua nhiều vòng. Cây nhỏ học điều chỉnh nhỏ; số vòng lớn không có nghĩa một cây riêng sâu.

**Cơ chế — [Kiến thức nền].** `F_t(x)=F_(t-1)(x)+η h_t(x)`. Với classification, gradient của
loss cho biết nên tăng/giảm margin ở mỗi dòng; các thư viện có thể dùng Hessian để tính bước.
Learning rate η điều chỉnh bước, depth/leaves điều chỉnh độ phức tạp, subsample/column sampling
tạo ngẫu nhiên. Metric AUC cho early stopping có thể khác loss BCE dùng học cây.

**Cấu hình và vai trò — [Sự thật từ repo].** Các mô hình V5.1 nông, số vòng được khóa trước
full fit; xem từng thư viện dưới. (Nguồn: `references/V5_01_Full_Refit.ipynb`, cells10–12.)
**Điểm mạnh/yếu — [Kiến thức nền].** Cây xử lý ngưỡng/tương tác tự nhiên nhưng có thể bỏ lỡ
vùng rủi ro hẹp hoặc học nhiễu nhóm hiếm. Trong dữ liệu này, audit V3 ghi cấu hình sâu hơn
B4 kém B2/B3; đó là bằng chứng cho lần thử cụ thể, không định luật “cây sâu luôn kém”.
(Nguồn: `V3_RESEARCH_STATE_original.md`, Track B.)

### LightGBM

**Trực giác — [Kiến thức nền].** Hãy coi LightGBM như người chọn tiếp câu hỏi phân biệt hữu
ích nhất ở các nhóm đang có. Những nhóm cần sửa có thể được chú ý khác nhau. Giới hạn số lá
ngăn việc chia thành quá nhiều trường hợp. Trong ensemble, nó có thể học trực tiếp hoặc sửa
điểm GLM đã có.

**Cơ chế — [Kiến thức nền].** Histogram gom giá trị vào bins để tìm split nhanh; cây có thể
phát triển theo leaf-wise với giới hạn depth/leaves. Native category và numeric TE là hai
nguồn biểu diễn khác nhau, có thể cùng tồn tại.

**Cấu hình — [Sự thật từ repo].** V1 depth2/leaves4, **2000** rounds, lr0,03,
subsample0,8/feature0,8/min_child50. V5.1 B2/B3/B6 cùng depth2, leaves **3/4/4**, lr
**0,03/0,03/0,025**, feature fraction **0,70/0,75/0,55**, min_child **80/60/100**, L2
**2/1/5**, full rounds **2800/2200/376**. (Nguồn: V1 cell14; V5.1 cell10;
`V5.1.zip::s6e11_v5/full/refit/refit.json`.) **[Suy luận]** Những giới hạn lá/lá tối thiểu và
phạt L2 là lựa chọn kiểm soát phương sai; giá trị chính xác là recipe thực nghiệm, không phải
tối ưu đã được chứng minh toàn cục.

**Điểm mạnh/yếu — [Sự thật từ repo].** B2 V3 **0,9506693**, B6 **0,9508124**; khác cả vai trò
và cấu hình nên không gọi chênh này là gain offset đã cô lập. (Nguồn: manifest V3, `files`.)
**Vai trò:** B2/B3 standalone; B5 là mean ba seed B6, B6 mean năm seed; LightGBM còn làm AUX
regressor ở M nhưng target AUX là feature quan sát được. (Nguồn: V3 cell11; NB37 source cell7.)

### XGBoost

**Trực giác — [Kiến thức nền].** XGBoost cũng là một nhóm cây sửa điểm từng vòng. Nó có thể
bắt đầu từ một điểm GLM riêng cho mỗi giao dịch. Khi nền đã tốt, cây chỉ cần tìm những ngoại
lệ theo tổ hợp feature. Các lá và mức phạt hạn chế việc sửa quá mạnh trên vài quan sát.

**Cơ chế — [Kiến thức nền].** Histogram/lossguide và regularization hỗ trợ cây nông; base_margin
là logit ban đầu theo dòng, khác với một scalar intercept chung. Khi predict phải đưa đúng
margin apply; bỏ nó hoặc cộng hai lần sẽ đổi mô hình.

**Cấu hình — [Sự thật từ repo].** V1 depth2, **3000** rounds, lr0,03, subsample0,8,
feature0,8; chọn **90%** outer train để fit mỗi seed. V5.1 C0/C2 dùng lossguide,
max_depth0, leaves **3/5**, lr **0,03/0,025**, min_child_weight **15/10**, feature
**0,65/0,50**, L2=3, max_bin256; full rounds **2543/844**. (Nguồn: V1 cell16;
V5.1 cell10; ZIP refit.json.) Max_depth0 không phải “cây vô hạn” ở đây vì vẫn giới hạn leaves.

**Điểm mạnh/yếu — [Sự thật từ repo].** C2 V3 có AUC **0,9508547**, thành viên đơn mạnh nhất
được ghi trong bank cuối; V4.4 offset giàu hơn lại không tốt hơn. (Nguồn: manifest V3;
V4.4_screen.json.) **Vai trò:** C0 độc lập, C2 offset trong V3/V5.1; F02e/F03a là các nhánh
XGB khác trong M, không nhận nhãn/OOF V3 làm input bắt buộc. (Nguồn: NB37 cell6, source9,11.)

### CatBoost

**Trực giác — [Kiến thức nền].** CatBoost là một cách tổ chức cây và xử lý category khác,
nên có thể sai ở các giao dịch khác LightGBM/XGBoost. Một thành viên chưa có AUC đơn cao nhất
vẫn có thể bổ sung ensemble. Độ đa dạng phải đo trên prediction, không chỉ nhìn tên thư viện.

**Cơ chế — [Kiến thức nền].** CatBoost hỗ trợ category và thống kê có thứ tự tùy cấu hình,
cùng các kiểu cây đối xứng. Trong cấu hình này các category nhỏ có ngưỡng one-hot lớn; không
quy mọi lợi ích cho ordered target statistics. Pool baseline là điểm ban đầu theo dòng.

**Cấu hình — [Sự thật từ repo].** V5.1 D1/D2 depth3, one_hot_max_size16, lr **0,03/0,025**,
L2 **10/15**, D1 random_strength1,5; rounds **3611/1178**; D1 ba seed, D2 năm seed.
(Nguồn: V5.1 cells3,10,12; ZIP refit.json.) **[Suy luận]** Cách dựng cây khác có thể tạo
diversity, nhưng hiệu quả phụ thuộc cả feature, regularization và seed.

**Điểm mạnh/yếu — [Sự thật từ repo].** D1 V3 **0,9498938** AUC đơn nhưng mean simplex weight
**13,2728%**; D2 **0,9507547**. (Nguồn: manifest V3, `files`, `mean_weights`.) Weight không
phải ablation gain. **Vai trò:** D1 standalone, D2 offset; không có CatBoost mới trong CORE4 M.
(Nguồn: V3 cell15; NB37 source17, MEMBERS.)

<a id="other-trees"></a>
## EBM, ExtraTrees và HistGradientBoosting

### EBM: các đường tác động có thể xem riêng

**Trực giác — [Kiến thức nền].** EBM giống một bảng điểm có một đường riêng cho mỗi biến.
Một số cặp biến có thêm bảng điều chỉnh chung. Người xem có thể hỏi một biến đang đóng góp
điểm theo vùng giá trị nào. Khi cộng nhiều hàm dễ nhìn, tổng vẫn là một mô hình phi tuyến.

**Cơ chế — [Kiến thức nền].** `z=b+Σf_j(x_j)+Σf_jk(x_j,x_k)`; boosting học các hàm trong bins,
bagging giúp ổn định. Dễ xem các shape không đồng nghĩa tác động nhân quả hoặc mọi feature
đầu vào đều dễ diễn giải, đặc biệt khi đầu vào đã là TE.

**Cấu hình — [Sự thật từ repo].** V5.5 đề xuất raw24, interactions8, outer_bags8 nhưng nhánh
đó thiếu dependency trong báo cáo đã nhận. V6 có EBM chạy thật AUC đơn **0,94862001**.
GM có max_bins1024/interactions25; M F03b dùng bins1024/interactions30/outer_bags4/max_leaves3,
raw/digit, không fraud-TE. (Nguồn: `V5_05_EBM_ExtraTrees.ipynb` cell0;
`v6.zip::s6e11_v6/run_k6_csins/components.csv`; GM cell0; NB37 source15/report69 §4.)

**Điểm mạnh/yếu — [Sự thật từ repo].** V6 thêm EBM cho ensemble **0,95109469**, chỉ thắng
**3/5** folds nên không qua gate; NB42 đổi digit EBM thành nominal giảm pillar **422,707 ppm**.
(Nguồn: V6 screening.csv; `reports/58_NB42_FULL_Results_20261209.txt`.) **Vai trò:** nhánh GM/V6/M;
không là thành viên của V3/V5.1. Hiệu quả tùy representation, không chỉ tên EBM.

### ExtraTrees: nhiều cây ngẫu nhiên

**Trực giác — [Kiến thức nền].** Thay vì tìm cùng các câu hỏi tốt nhất, nhiều cây thử những
ngưỡng ngẫu nhiên khác nhau rồi bỏ phiếu. Nhiễu của từng cây có thể bù nhau khi trung bình.
Nhưng cả nhóm vẫn có thể bỏ lỡ tín hiệu chính nếu các split không đủ phù hợp.

**Cơ chế — [Kiến thức nền].** Đây là averaging cây ngẫu nhiên, không phải chuỗi boosting
sửa gradient. Các giới hạn leaf samples và depth kiểm soát overfitting.

**Cấu hình — [Sự thật từ repo].** V5.5: **200 cây**, max_depth=None, min_samples_leaf30,
69 tree features với one-hot category. (Nguồn: `version/Submit_V5/Notebooks/V5_05_EBM_ExtraTrees.ipynb`, cell0.)
**Điểm mạnh/yếu:** báo cáo ngoài workspace ghi đơn **0,93821414**, ensemble **0,95106563**,
không tốt hơn V3; ZIP gốc chưa có. (Nguồn: `C:/Users/ADMIN/Downloads/Bao_cao_tom_tat_V5_1_den_V5_6_S6E11.md`,
bảng V5.5 và nhận xét.) **Vai trò:** ứng viên ngoài luồng, chưa được đưa vào V5.1.

### HistGradientBoosting

**Trực giác — [Kiến thức nền].** Nó cũng gom giá trị vào bins để học cây nhanh. Cây sau sửa
loss của cây trước. Một implementation khác có thể giúp kiểm code khi thiếu thư viện,
nhưng không biến thành bằng chứng cho thuật toán bị thiếu.

**Cơ chế — [Kiến thức nền].** Boosting trên histogram với giới hạn lá và regularization.
**Cấu hình — [Sự thật từ repo].** D3 nghiên cứu V3 dùng max_leaf_nodes4, depth2, ba seed;
OOF **0,9501814**, không được giữ. (Nguồn: `V3_RESEARCH_STATE_original.md`, Track D.)
**Điểm mạnh/yếu/vai trò:** D3 có score thật trong hồ sơ nhưng không vào manifest; ở một số
notebook GM nó còn là smoke surrogate. Nguồn: manifest V3 và các nhánh SMOKE trong NB01–09.

<a id="neural"></a>
## Các mạng neural: phân biệt bốn tên

### ResMLP và MLPClassifier surrogate

**Trực giác — [Kiến thức nền].** Một mạng nhiều lớp học các cách kết hợp tín hiệu qua các
tầng. Residual connection cho phép một tầng chỉ sửa biểu diễn đã có. Dropout khiến mạng
không quá dựa vào một nhóm kích hoạt. Mạng có thể tìm hình học khác cây nhưng cần kiểm chi phí.

**Cơ chế — [Kiến thức nền].** Các phép affine và activation phi tuyến được tối ưu bằng
backpropagation; nhánh skip có dạng `h_next=h+f(h)`.
**Cấu hình — [Sự thật từ repo].** NB04 ResMLP FULL hidden192/bottleneck96/head64,
batch2048, epochs18, lr0,0015, weight_decay0,02; có cấu hình SMOKE riêng.
(Nguồn: `notebooks/04_GM8_RankGauss_ResMLP.ipynb`, cell1, `RESMLP_PARAMS`.)
**Điểm mạnh/yếu/vai trò:** chỉ bằng chứng smoke trong hồ sơ, không công bố gain FULL.
MLPClassifier xuất hiện ở fallback/smoke, không tự đồng nhất với ResMLP PyTorch. (Nguồn: cùng
notebook nhánh training/surrogate; [bản đồ](00_version_map.md), NB04.)

**[Sự thật từ repo]** MLPClassifier fallback NB04 dùng hidden lấy từ hidden/bottleneck của
SMOKE config, activation ReLU, solver Adam, alpha **0,05**, learning_rate_init **0,002**,
max_iter **16**; NB07 surrogate lại dùng hidden **64/32**, alpha **0,10**, batch **256**,
max_iter **16**. Nguồn: NB04 cell10 và NB07 cell10, constructor MLPClassifier.
Đây là hai recipe thay thế, không phải cấu hình FULL đã đo của mạng thật.
**[Suy luận]** Hidden/dropout/weight decay và budget là đánh đổi độ linh hoạt/chi phí; chưa có
FULL ablation chứng minh lựa chọn cụ thể tối ưu trên dữ liệu này.

**[Kiến thức nền]** Tail averaging/SWA trung bình trọng số ở các mốc cuối train mạng, giống
chọn một vị trí ổn định hơn từ nhiều bước đi. Nó khác trung bình prediction của các seed.
Các mốc phải cùng architecture và cùng quá trình fit để cộng được trọng số.
**[Sự thật từ repo]** NB04/NB07 đặt tail SWA **3** trong FULL config, cell1 của mỗi notebook;
không có FULL paired gain riêng của SWA trong hồ sơ đã kiểm.

### DCNv2 với Fourier features

**Trực giác — [Kiến thức nền].** Một nhánh học tương tác trực tiếp giữa các biến, nhánh kia
học biểu diễn sâu. Fourier features cho các hàm sin/cos để nhìn các thay đổi có tính dao động.
Kết hợp chúng là một giả thuyết về representation, chưa nói dữ liệu thật có quy luật tuần hoàn.

**Cơ chế — [Kiến thức nền].** Cross network tạo các tích tương tác qua nhiều tầng, có thể
dùng low-rank; mạng deep chạy song song, rồi hợp nhất.
**Cấu hình — [Sự thật từ repo].** NB07 FULL fourier_freqs96, out_dim160, cross_layers3,
cross_rank32, deep_dim128, epochs18, batch2048. (Nguồn: NB07 cell1, `FOURIER_DCN_PARAMS`.)
**Điểm mạnh/yếu/vai trò:** nhánh GM mở rộng, chưa FULL xác nhận; không phải RealMLP M và không
vào V5.1. (Nguồn: `reports/onboarding/03_timeline.md`, hàng NB07.)

### RealMLP

**Trực giác — [Kiến thức nền].** Đây là một pipeline mạng cho dữ liệu bảng với preprocessing
và regularization được đóng gói. Nhiều thành viên trong ensemble mạng giúp giảm nhạy của một
lần học. Nó học từ các cột giao dịch, không đọc câu văn hoặc dùng mô hình ngôn ngữ pretrained.

**Cơ chế — [Kiến thức nền].** Numeric transformations/embeddings đưa input vào mạng MLP;
gradient descent học các trọng số, kết quả có thể được trung bình qua ensemble.
**Cấu hình — [Sự thật từ repo].** M F04c dùng hidden **512/256/128**, SiLU, periodic embeddings,
**3 epochs**, n_ens16, batch288. (Nguồn: NB37 cell6 → source13; report69 §4.)
**Điểm mạnh/yếu:** NB41 tăng n_ens16→32 tăng pillar **16,045 ppm**, nhưng M secondary giảm
**2,470 ppm**, không qua gate. (Nguồn: `reports/53_NB40_NB41_FULL_Results_20261209.txt`.)
**Vai trò:** nhánh Layer-2/Atomic/M; không hiện diện trong V1/V3/V5.1.

### TabM

**Trực giác — [Kiến thức nền].** TabM cho nhiều dự đoán mạng chia sẻ một phần công việc,
thay vì train hoàn toàn tách từng mạng. Các head có thể xử lý cùng input khác nhau.
Chia sẻ tính toán tiết kiệm chi phí nhưng các head không phải các nguồn dữ liệu độc lập.

**Cơ chế — [Kiến thức nền].** Các biến thể của cùng mạng được tạo hiệu quả bằng tham số
chia sẻ và modulation riêng; trung bình prediction các head.
**Cấu hình — [Sự thật từ repo].** Nhánh residual `enh_res_tabm16` của C68 dùng **16 head**,
periodic embedding và tail averaging. (Nguồn: `outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb`,
cell12; report69 §3.) **Điểm mạnh/yếu/vai trò:** production coefficient lưu sau làm tròn
**0,00000**; không có cơ sở quy gain C68 cho TabM. (Nguồn: cùng report69, đoạn cuối §3.)

<a id="kernel"></a>
## Kernel/Nystroem

**Trực giác — [Kiến thức nền].** Thay vì hỏi một giao dịch ở phía nào của ngưỡng, kernel hỏi
nó giống các giao dịch đại diện đến đâu. Một điểm có thể gần nhiều mẫu chuẩn ở các mức độ.
Sau khi biểu diễn bằng độ giống ấy, một classifier tuyến tính có thể tạo biên cong trong
không gian gốc. Khoảng cách phải được chuẩn hóa để đơn vị lớn không áp đảo.

**Cơ chế — [Kiến thức nền].** RBF dùng `exp(-γ||x-c||²)`; Nystroem chọn landmarks để xấp xỉ
kernel matrix bằng số chiều vừa phải, sau đó fit logistic regression.
**Cấu hình — [Sự thật từ repo].** NB09 có RBF fine/broad và polynomial bậc3, mỗi khối FULL
**384** landmarks, C=0,06, max_iter600, tol1e-5. (Nguồn: NB09 cell1, `KERNEL_GLM_PARAMS`.)
**Điểm mạnh/yếu/vai trò:** chỉ smoke, chưa FULL/LB xác nhận; là nhánh GM mở rộng, không vào
V3/V5.1. (Nguồn: [bản đồ](00_version_map.md), NB09.) **[Suy luận]** Kernel có thể bổ sung
hình học khác cây, đổi lại nhạy scaling/landmarks và chi phí representation.

<a id="features"></a>
## Learner phụ và representation cần phân biệt

### Ridge và AUX regression

**Trực giác — [Kiến thức nền].** Ta có thể dự đoán một giá trị thông thường của giao dịch,
rồi hỏi giá trị thực khác dự đoán bao nhiêu. Điều này giống ước lượng mức chi tiêu hợp lý
theo ngữ cảnh. Sai lệch lớn chỉ là một dấu hiệu, chưa tự đồng nghĩa fraud.

**Cơ chế — [Kiến thức nền].** Ridge tối thiểu hóa squared error cộng L2; AUX có thể dùng
GBDT regression. Prediction và residual trở thành feature cho classifier cuối.
**Cấu hình — [Sự thật từ repo].** C68 có Ridge behavioral surprise; M dùng LightGBM regressors
cho velocity và log1p(amount), tạo **4** cột pred/residual cộng **6** group z-score thành **10**
AUX features. (Nguồn: NB37 source6–7; report69 §§3–4.) C68 dùng
`Ridge(alpha=100.0)` sau StandardScaler cho behavioral surprise; nguồn:
`outputs/champion94868_drive_audit_20261207/received/notebooks/S6E11_Ultimate_Independent_PureMLDL.ipynb`,
cell8. M dùng LGBMRegressor **200** estimators, learning_rate **0,05**, leaves **15**,
subsample/colsample **0,8/0,8**, random_state **42**; nguồn: NB37 cell6 → ORIGINAL_CELLS[6].
Không gán alpha Ridge của C68 cho regressor của M.
**Điểm mạnh/yếu/vai trò:** target AUX là X quan sát được, không phải fraud y; vẫn phải fit
đúng fold để feature ngoài mẫu phù hợp. (Nguồn: cùng source6–7.)
**[Suy luận]** Phạt Ridge và giới hạn lá AUX có thể giúp residual không quá nhạy một fit;
chưa có ablation tách gain riêng của từng AUX trong các kết quả canonical.

### Smoother và tensor spline

**Trực giác — [Kiến thức nền].** Sau khi mô hình lớn có điểm nền, một mô hình nhỏ sửa những
độ lệch mềm theo vùng dữ liệu. Nếu phạt mạnh, đường sửa sẽ ít lượn. Nếu thêm quá nhiều basis,
nó có thể bắt nhiễu của các vùng hiếm.

**Cơ chế — [Kiến thức nền].** Dùng basis spline/tensor để tạo correction cộng vào logit,
fit có phạt hệ số hoặc phạt độ cong. Basis là representation; smoother là learner dùng chúng.
**Cấu hình — [Sự thật từ repo].** NB19 chỉ đổi penalty **160→320**; control OOF
**0,950874787600**, candidate **0,950877025580**, kết luận INCONCLUSIVE. (Nguồn:
`reports/19_SmootherL2_FULL_results_20261130.md`.) **Vai trò:** Atomic/LocalRisk ngoài V5.1.
**Điểm mạnh/yếu:** gain rất nhỏ và public candidate **0,95236** dưới gốc **0,95237**, không
chứng minh penalty tối ưu hoặc hết khả năng cải thiện. (Nguồn: cùng report19.)

### Density, peakiness, Atomic và LocalRisk

**Trực giác — [Kiến thức nền].** Một giá trị có thể bất thường vì hiếm, hoặc vì xuất hiện
dày đặc hơn hàng xóm. Hai tình huống ấy khác nhau. Thống kê cục bộ cho thuật toán thấy hình
dáng dữ liệu quanh một giá trị mà một threshold đơn lẻ có thể bỏ qua.

**Cơ chế — [Kiến thức nền].** Frequency đếm tại key, density đếm vùng lân cận, peakiness so
đếm ở tâm với vùng quanh. Nếu phân tách theo y, đó là supervised feature phải cross-fit;
chỉ dùng X thì không phải fraud-TE. LocalRisk ước lượng mức fraud quanh vị trí/ngữ cảnh.
**Cấu hình — [Sự thật từ repo].** NB12 thử robust density; NB13 thêm peakiness; AtomicV2
dùng bốn numeric fields với window trong source; NB24 thêm local target-risk lên smoother.
(Nguồn: NB12 cells0,6; NB13 cells0,6; ZIP95.237 `src/numerical_signals.py`; NB24 cell0.)
**Điểm mạnh/yếu:** NB12 density public thấp hơn anchor theo từng biến thể; NB24 có OOF
**0,950897680630**, public **0,95239**. (Nguồn: `reports/experiment_history.md`, NB12;
`reports/24_Results_and_25_ContextRisk_Handoff.md`.) **Vai trò:** nhánh khác; không kể thành
feature đã thêm vào V5.1. Không dùng một công thức “density” chung cho mọi notebook.

<a id="loss"></a>
## Loss, offset, ranking và focal

**Trực giác — [Kiến thức nền].** Loss là cách chấm lỗi trong lúc học. Chấm xác suất từng dòng
khác với chấm thứ tự giữa một positive và một negative. Một loss chú ý ví dụ khó có thể làm
mạng/cây dành công sức khác đi. Đổi loss cũng có thể đổi calibration, nên phải kiểm cả đầu ra.

**Cơ chế — [Kiến thức nền].** BCE là `-y log p-(1-y)log(1-p)`. Offset dùng
`p=sigmoid(m_GLM+F_tree)` nhưng vẫn fit nhãn phân loại, không mặc định hồi quy trực tiếp y-p.
Ranking loss so cặp; focal là một họ reweight lỗi. Phiên bản focal của repo có công thức riêng,
không được thay bằng công thức focal tiêu chuẩn rồi nói hai thứ tương đương.

**Cấu hình — [Sự thật từ repo].** V5.4 thử XGB pairwise/LGB lambdarank, **320** vòng và nhóm
ngẫu nhiên **256** dòng; NB06 thử hybrid BCE/pairwise với α=0,35, margin1,5; NB08 dùng
`Convex Beta-Focal Log-Odds` gamma1,25 và LGB leaves7/depth3. (Nguồn: V5.4 cell0;
NB06 cell1; NB08 cells1,6.) **[Suy luận]** Cách nhấn mạnh vùng khó có thể hữu ích nhưng chưa
có bằng chứng rằng BCE của bản gốc đã “sai” chỉ vì bài toán chấm AUC.

**Điểm mạnh/yếu/vai trò — [Sự thật từ repo].** Báo cáo V5.4 ghi ensemble XGB ranking
**0,95105515**, LGB ranking **0,95107486**, không qua gate; ZIP gốc chưa có. NB06/NB08
chỉ smoke được xác minh trong hồ sơ. (Nguồn: báo cáo V5.1–V5.6 trong Downloads, bảng V5.4;
[bản đồ](00_version_map.md), §5.1.) Không có ranking/focal trong TASK refit V5.1.

<a id="ensemble"></a>
## Ensemble, multi-seed, stacking và selector

### Blending, bagging và stacking

**Trực giác — [Kiến thức nền].** Nhiều người cùng chấm rủi ro có thể bù điểm mù của nhau.
Nếu họ dựa vào cùng một nguồn tin, số người tăng không tạo thêm nhiều độc lập. Một bộ trưởng
nhóm có thể giữ tỷ lệ cố định hoặc học cách phối từ các ví dụ đã có prediction ngoài mẫu.

**Cơ chế — [Kiến thức nền].** Bagging/multi-seed trung bình các fit; blending trộn prediction;
stacking học meta-model từ prediction base models. OOF của base giúp tránh fit meta trên
prediction in-sample, nhưng validation toàn hệ còn phải giữ outer-held ngoài toàn quá trình.
Không lấy trung bình AUC các thành viên để thành AUC ensemble.

**Cấu hình — [Sự thật từ repo].** V1 rank blend 45/35/20; V3 simplex nonnegative sum1 trên
standardized logits, BCE+L2=1e-4, SLSQP maxiter200; calibration C10. V5.1 dùng OOF V3 để học
lại cùng recipe rồi áp test mới. (Nguồn: V1 cell20; V3 cell17,19; V5.1 cell5,12.)
Mean weights V3 và correlation OOF đọc từ artifact thật ở hai hình dưới. Weight không phải
độ quan trọng feature và không chứng minh gain riêng của một nhánh.

![Weights V3](figures/02_v3_weights.png)
![Tương quan OOF V3](figures/03_v3_oof_correlation.png)

**[Sự thật từ repo]** Nguồn hình: manifest V3 `mean_weights` và các `*_oof.npy` gốc;
[_evidence/full/facts.json](_evidence/full/facts.json), `V3_OOF_correlation_recomputed`;
[make_figures.py](figures/make_figures.py). B5 dùng subset seed B6 và A3 đi vào các offset:
không diễn giải mean weight nhỏ thành “xóa A3 không ảnh hưởng”. (Nguồn: V3 cells9,11.)

### Simplex, residual decomposition và calibration

**Trực giác — [Kiến thức nền].** Simplex chia một tổng trọng số hữu hạn giữa các ý kiến đã
được căn thang. Residual decomposition giữ một ý kiến làm nền rồi chỉ học mức điều chỉnh
của các ý kiến khác. Calibration chuyển điểm chung sang thang xác suất để độ lớn có nghĩa hơn.

**Cơ chế — [Kiến thức nền].** Simplex: `Σw=1,w≥0`. Residual stack:
`z=z_base+Σw_j(z_j-z_base)`. Khi khai triển, coefficient nền có thể khác hệ số w hiển thị.
Platt: `p=σ(a z+b)`; a>0 giữ thứ hạng của z nên không tự tăng AUC.

**Cấu hình — [Sự thật từ repo].** V3 optimizer còn fit scale/intercept, nhưng blend chỉ dùng
w rồi calibration chung. W nằm trên miền lồi không chứng minh joint parameterization a×w
là strictly convex. M NB37 phối residual-decomposition và rank-logit meta **50/50**, sau đó
phối CV/full-refit **50/50**; outer C68/M cũng có một blend **50/50** khác. (Nguồn: V3 cell17;
NB37 source17,19; report69 §5.) **Vai trò:** các tầng có scope khác, không dùng một con số
50/50 để mô tả tất cả. Mean coefficients/LOFO cần đúng base và đúng thang.

### Selector, Holm và mô phỏng private

**Trực giác — [Kiến thức nền].** Selector là quy tắc chọn ứng viên sau khi đã có các prediction.
Nó giống một người xét hồ sơ, không tạo tín hiệu đầu vào mới. Nếu xem quá nhiều hồ sơ rồi
chọn cao nhất, cần tính đến may mắn do nhiều phép thử.

**Cơ chế — [Kiến thức nền].** So ứng viên với anchor, áp ngưỡng gain/fold wins và hiệu chỉnh
nhiều kiểm định như Holm. Các chia mẫu mô phỏng private chỉ đo độ nhạy có điều kiện trên
prediction đang có, không tạo nhãn private Kaggle.

**Cấu hình — [Sự thật từ repo].** NB15 có Holm stepdown và gate `p_holm<0,05`, cùng điều kiện
gain/stability, trả “no candidate” khi không đạt; NB39 chỉ fit scalar weight trên held endpoints.
(Nguồn: NB15 cell5, `holm_stepdown_adjust`/`_select_slot1_from_holm_table`; NB39 cell0.)
**Điểm mạnh/yếu:** NB15 không có candidate mới qua gate; NB39 learned weight thấp hơn fixed50
trên holdout **0,950079083826 vs0,950115658423**. (Nguồn: `reports/onboarding/03_timeline.md`,
NB15; `reports/47_NB39_Holdout_Results_20261208.txt`.) **Vai trò:** nghiên cứu ngoài luồng;
không diễn giải selector như một base model của V5.1.

### Orthogonal và delta anchoring

**Trực giác — [Kiến thức nền].** Orthogonal trong ghi chép dự án thường nói các nhánh dự đoán
khác nhau, không phải một phép trực giao toán học đã chứng minh. Delta anchoring giữ prediction
gốc rồi thêm chênh giữa candidate và control vừa tái lập. Nó cố tránh việc sai khác môi trường
làm trôi toàn bộ baseline. Cả hai vẫn cần validation.

**Cơ chế/cấu hình — [Sự thật từ repo].** Một công thức anchor trong họ GM là
`z_anchored=z_A+(z_candidate-z_control)`, rồi có thể phối với V5.1 test. (Nguồn:
`notebooks/01_GM8_StLGB_CatRel.ipynb`, phần export/anchor; `reports/experiment_history.md`, hai mốc.)
**Điểm mạnh/yếu/vai trò — [Suy luận].** Nó cô lập thay đổi prediction tốt hơn thay luôn CSV
baseline, nhưng không đảm bảo baseline/candidate được đánh giá ngoài mẫu đúng. Correlation
thấp hơn không tự chứng minh thêm thông tin có ích.

Đọc [từng phiên bản](04_version_by_version.md) để gắn các cơ chế trên với quyết định thật,
và [hạn chế](05_limitations_and_future.md) để biết điều gì còn chưa được xác nhận.
