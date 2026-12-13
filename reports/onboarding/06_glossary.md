# Từ điển thuật ngữ A–Z

[Về tổng quan](PROJECT_OVERVIEW.md) · [Kiến thức nền và mô hình](02_models.md#s4)

<a id="s12"></a>
## 12. Từ điển

Đây là giải thích khái niệm để đọc repo. Các ví dụ trong cột giải thích là minh họa, không là kết quả thí nghiệm mới. Muốn tra tham số và điểm cụ thể, dùng mục6/7 của bộ tài liệu.

| Thuật ngữ | Giải thích đơn giản | Nơi cần nhớ trong dự án |
|---|---|---|
| Ablation | Bỏ/thay một thành phần rồi so với đối chứng để đo đóng góp trong điều kiện đó | LOFO M; năm arm NB30 |
| Accelerator | Thiết bị tăng tốc tính toán, ví dụ GPU | FULL NB37 dùng GPU; smoke dùng CPU |
| Anchor | Prediction nền được giữ để so hoặc cộng hiệu chỉnh | F02e là nền residual meta M; NB24 là public anchor của một nhánh |
| AP / average precision | Tóm tắt chất lượng xếp ưu tiên positives theo precision–recall | Metric phụ trong nhiều báo cáo; không thay AUC |
| Atomic / atomic support | Trong repo, thống kê quanh các giá trị số rời rạc/lặp lại; cần đọc đúng định nghĩa phiên bản | AtomicV2 của ZIP95.237 khác LocalTargetRisk24 |
| Atomic write | Ghi ra file tạm hoàn chỉnh rồi đổi sang file đích | Tránh dùng cache/CSV ghi dở ở NB37 |
| AUX / auxiliary target | Mục tiêu phụ là một cột đầu vào được dự đoán từ các cột khác | Velocity/log-amount trong M |
| Backoff | Khi nhóm quá hiếm/chưa gặp, dùng thống kê cấp rộng hơn | EB hierarchy của C68 |
| Bagging | Phối nhiều lần fit trên các chia mẫu/khởi tạo để bớt nhạy với một lần học | Fold ensemble, seeds, EBM outer bags |
| Base margin / offset | Điểm nền trên thang logit đưa cho mô hình sửa thêm | F01e →F02e |
| Base model / pillar | Một nhánh prediction cấp dưới để tầng khác phối | CORE4 có bốn pillar cuối |
| BCE / binary cross-entropy | Hàm phạt xác suất sai trong bài toán hai lớp; cũng gọi binary logloss | Model/stacker thường tối ưu BCE dù đánh giá AUC |
| Blending | Phối các vector prediction theo một quy tắc/trọng số | Ngoài cùng C68/M |
| Boosting | Học nhiều mô hình nhỏ nối tiếp, mỗi bước sửa phần còn thiếu | LightGBM/XGBoost/CatBoost |
| Calibration | Chỉnh thang điểm để xác suất phù hợp hơn với tần suất thực | Platt của C68, thử nghiệm NB40 |
| Candidate | Bản thử nghiệm chờ đạt điều kiện chọn/đo | CSV có tên riêng, khác default được giữ |
| Categorical / nominal | Biến chỉ loại, các mã không mang thứ tự độ lớn | Merchant/card/auth/channel/device; digit typing NB42 |
| Checkpoint | Mốc dữ liệu/trạng thái đã lưu để tiếp tục khi ngắt | `nb37_checkpoint.json` cùng caches |
| Clip | Chặn giá trị trong một đoạn | Tránh logit0/1 vô hạn |
| Conditional interval | Khoảng bất định tính khi coi prediction đã fit là cố định | Không bao gồm mọi bất định chọn mô hình/refit |
| Control / baseline | Bản đối chứng dùng so với thay đổi | Control phải cùng ID/fold/scope với candidate |
| Cross-fit | Tạo feature/prediction cho một block từ phần khác, loại block đó khỏi fit | Training TE và GLM offsets |
| Cross-validation / CV | Chia train thành các phần học/kiểm luân phiên | M dùng canonical folds; khác công thức test refit |
| CVaR | Conditional Value at Risk: tóm tắt phần đuôi xấu của một phân phối kết quả | Chỉ số mô phỏng trong NB15, không là private thật |
| DeLong | Phương pháp ước lượng bất định AUC/chênh AUC từ prediction có nhãn | Nhiều báo cáo paired comparisons |
| Density | Độ dày số quan sát quanh giá trị/nhóm theo định nghĩa source | NB12/NB13/Atomic; không đồng nghĩa target risk |
| Digit feature | Feature từ phần nguyên/phần lẻ/chữ số đầu/cuối của số | M và C68 |
| Drift | Prediction/feature/phân phối bị dịch giữa hai điều kiện | Control tái tạo hoặc CV so full-refit |
| Early stopping / ES | Dùng phần kiểm bên trong để chọn khi nào dừng học | XGB M chọn số vòng rồi refit |
| EBM | Explainable Boosting Machine, mô hình cộng các hàm biến và tương tác | F03b; không phải neural network |
| ECDF | Empirical cumulative distribution function, tỷ lệ reference đứng trước một giá trị | Rank-logit meta; map query từ reference training |
| Embedding | Vector số học được cho một giá trị/nhóm | Category/periodic embedding trong neural tabular; không là LLM embedding |
| Empirical Bayes / EB | Ước lượng nhóm được co về prior ước lượng từ dữ liệu | TE pooling/backoff |
| Ensemble | Hệ kết hợp nhiều mô hình | C68, M và blend ngoài |
| Epoch | Một lượt đi qua dữ liệu training của mạng neural | Epoch của RealMLP khác boosting round |
| Feature engineering / FE | Tạo biểu diễn đầu vào từ các cột quan sát | Chữ số, spline, count, AUX, group deviation |
| Fit | Học tham số từ dữ liệu được phép dùng | Không gọi đọc cache là fit |
| Focal loss | Nhóm ý tưởng giảm ảnh hưởng ví dụ dễ; repo có biến thể riêng | NB08/NB14; không loss cuối của M XGB |
| Fold | Một phần của cách chia dữ liệu | Cần giữ fold metadata cạnh prediction |
| FP32 / FP64 | Số thực độ chính xác32/64bit | Có thể ảnh hưởng parity khi lưu/resume; C68 GLM dùng FP64 |
| Full refit | Học lại recipe đã chọn trên toàn train | Dùng dự đoán test; không thay OOF |
| FULL | Chế độ xử lý đầy đủ theo notebook, chỉ kích hoạt trên Kaggle theo quy tắc | Có notebook FULL không train, ví dụ audit/blend |
| Gate | Các điều kiện chọn/loại đã đặt trước | Pooled/macro gain, fold wins, worst fold, metric phụ |
| GBDT | Gradient-boosted decision trees, tổ hợp cây sửa nối tiếp | LGB/XGB/CB |
| GLM | Generalized linear model; ở đây chủ yếu logistic trên feature được thiết kế | F01e và nhiều pillar C68/Grandmaster |
| Group z-score | Giá trị trừ trung bình nhóm rồi chia độ lệch chuẩn nhóm | Feature đo khác thường theo ngữ cảnh |
| Hinge | Hàm có điểm gãy, như max(0,x-k) | Bổ sung hình dạng cho GLM |
| Holdout | Tập được giữ ra khỏi fit trong một phép đánh giá | NB17 holdout, NB39 cachedH; scope khác nhau |
| Hyperparameter | Cấu hình người viết chọn trước fit, như depth/lr/C | Không nhầm với hệ số học được |
| ID alignment | Ghép prediction theo khóa ID và sắp theo sample | Không ghép hai CSV chỉ bằng vị trí dòng |
| Inductive | Map/mô hình học từ reference rồi áp cho query mà không dùng nhãn query | Cần kiểm đúng tầng; tên hàm không chứng nhận toàn pipeline |
| Inference | Áp model đã fit để tạo prediction | Query có thể là heldout hoặc test |
| Inner / outer | Vòng chia bên trong/bên ngoài của một tầng đánh giá | Phải nói rõ inner TE, offset, ES hay meta |
| KCNT | Tên count features của M, log1p tần suất khóa | Label-free, khác target encoding |
| Leakage | Thông tin đáng lẽ không biết ở lúc kiểm lọt vào quá trình học/chọn | Nhãn held-fold, TE, phụ thuộc giữa tầng meta/base |
| Leaderboard / LB | Bảng điểm do cuộc thi tính bằng nhãn test ẩn | Public/private phải ghi riêng |
| Lineage | Dấu vết từ source/data/fold/model đến prediction | Cần hơn một tên file “final” |
| LOFO | Leave-one-family-out, bỏ một họ mô hình | Ablation CORE4 M |
| LOO / LOPO | Leave-one-out/pillar-out, bỏ một quan sát hoặc một nhánh tùy ngữ cảnh | LOO count khác bỏ pillar |
| Logit | ln(p/(1-p)), đổi xác suất sang log-odds | Thang phối nhiều ensemble trong repo |
| Logloss | Metric phạt mức tự tin sai của prediction xác suất | Không suy logloss giảm thì AUC tăng |
| Macro / mean-fold AUC | Trung bình AUC riêng từng fold | Khác pooled AUC trên OOF ghép |
| Manifest | Danh mục file, schema, hash/context được lưu | Kiểm đúng cache trước resume |
| Meta-model / stacker | Mô hình học cách phối base predictions | Residual decomposition, rank-logit |
| MLP | Multi-layer perceptron, mạng neural nhiều lớp | RealMLP/ResMLP là các biến thể khác nhau |
| Nested validation | Tổ chức vòng học/chọn bên trong một vòng đánh giá ngoài | Fully nested đòi giữ ranh giới ở mọi tầng |
| Nondeterminism | Cùng cấu hình vẫn có thể khác một chút do trình tự tính toán/hardware | Không hứa retrain byte-exact |
| Odds | p/(1-p), tỷ số xảy ra/không xảy ra | Logit là log của odds |
| OHE | One-hot encoding, biến một loại thành các cột cờ | Feature GLM, khác mã loại có thứ tự |
| OOF | Out-of-fold prediction cho dòng train từ model chưa học dòng đó | Không tạo từ test hoặc full-refit train prediction |
| OOV | Out-of-vocabulary, giá trị chưa có trong vocabulary reference | Key/category mapping phải xử lý xác định |
| Overfit | Học quá sát dữ liệu/feedback đã xem và kém tổng quát | Có thể xảy ra do chọn nhiều lần trên OOF/LB |
| Paired comparison | So hai prediction trên cùng dòng/nhãn/fold | Giúp tách tác động thay đổi khỏi khác cách chia |
| Peakiness | Độ nổi của số đếm tại một giá trị so với lân cận | NB13; khác fraud probability |
| Percentile / quantile | Vị trí theo phần trăm thứ hạng / giá trị tại vị trí đó | Rank meta, spline knots và CQ |
| Pipeline / recipe | Chuỗi feature→fit→predict→phối và cấu hình đi kèm | Phải kiểm cả recipe production nếu muốn diễn giải test |
| Platt calibration | Logistic regression từ logit/score sang xác suất đã hiệu chỉnh | Một tầng của C68 |
| Pooled AUC | Ghép prediction theo dòng rồi tính một AUC | Không tự bằng mean-fold AUC |
| ppm / bp | Đơn vị thay đổi AUC:1ppm=0,000001;1bp=0,0001=100ppm | Tránh nhầm gain nhỏ với phần trăm accuracy |
| Prior | Mức tham chiếu ban đầu trước khi cập nhật số đếm nhóm | Smoothing TE |
| Private / public LB | Điểm trên hai phần test do tổ chức giữ nhãn; public thường hiện trong quá trình thi | Tỷ lệ thực của cuộc thi chưa có bằng chứng trong repo |
| Production prediction | Prediction recipe dùng xuất submission | Không đồng nghĩa hệ thống triển khai ngân hàng |
| Rank-Gauss | Đổi theo thứ hạng để có phân phối gần chuẩn | Hướng NB04/NB09; không là mọi preprocessing cuối |
| Rank-logit | Đổi percentile thành logit rồi học tầng phối | Meta thứ hai của M |
| Reference / query | Tập dùng xây map hoặc fit / tập cần áp map để dự đoán | Query không cung cấp nhãn để fit |
| Regularization | Phạt độ lớn/phức tạp để hạn chế học nhiễu | L2 trong GLM, smoother và meta |
| Residual | Phần sai lệch/phần hiệu chỉnh so với nền | Cần đọc đúng objective; không luôn là fit y-p trực tiếp |
| Resume | Tiếp tục từ checkpoint đã kiểm đúng context | Không là train lại từ đầu hoặc dùng cache tùy ý |
| ROC-AUC | Diện tích dưới ROC; đo thứ hạng gian lận so với hợp lệ, ties tính nửa | Metric chính của dự án |
| Seed | Số khởi tạo bộ sinh ngẫu nhiên | Có source mà seed còn chọn geometry, như C61 |
| SHA-256 | Dấu vân tay của bytes file; bytes thay thì hash thường thay | Nhận diện output/input/source, không chứng minh metric đúng |
| Sigmoid | 1/(1+exp(-z)), đổi logit thành xác suất | Bước cuối sau phối logits |
| SMOKE | Chạy nhỏ để kiểm kỹ thuật trong giới hạn local | Không dùng để chọn mô hình thắng |
| Smoothing / shrinkage | Co ước lượng nhóm ít dữ liệu về mức tham chiếu | Giảm độ cực đoan của TE; khác smoother model |
| Smoother | Model bù logit bằng hàm cơ sở trơn theo source | NB19–28, không phải chỉ một tham số smoothing TE |
| Spline | Đường/hàm ghép từ các đoạn để biểu diễn quan hệ cong | Feature GLM và nhánh tensor spline lịch sử |
| Stacking | Học model phối từ prediction của base models | Bên trong C68 và M |
| Standalone | Model học trực tiếp, không nhận một model khác làm offset | F03a của M; không có nghĩa notebook không cần input |
| Stress-test | Thử độ nhạy dưới các cách lấy mẫu/điều kiện giả định | Không thay hidden-private evaluation |
| Surrogate / proxy | Thành phần thay thế để kiểm một nhánh kỹ thuật | Phải ghi rõ; không là thuật toán thật đã chạy |
| Synthetic | Dữ liệu/fixture được tạo; cần nói rõ phạm vi | M smoke fixture là tổng hợp; official data được repo mô tả synthetic |
| Target encoding / TE | Mã hóa khóa/nhóm bằng thống kê nhãn từ reference | Cần crossfit và đúng outer scope |
| Test | Dữ liệu cần dự đoán, không có target trong workspace | Prediction test không phải OOF |
| Train | Dữ liệu có nhãn dùng học/kiểm bằng cách chia phù hợp | Không fit model đầy đủ trên local trong lượt này |
| Transductive | Dùng thông tin predictor của query/test, không nhất thiết dùng nhãn | Một số count pool lịch sử; không gọi tự động là label leakage |
| Validation | Đánh giá trên dữ liệu giữ ra theo protocol cụ thể | Cần ghi scope, seed, fold và tầng |
| Vocabulary | Danh sách giá trị/khóa đã biết khi xây mã | M key vocab toàn train khác vocabulary riêng outer-fit |
| Weight | Hệ số phối/hệ số học; phải đọc đúng thang và công thức | Residual weights không phải tỷ lệ xác suất thường |
| Z-score | Giá trị chuẩn hóa bằng trung bình và độ lệch chuẩn | Feature theo nhóm; khác z-statistic của kiểm định |

Nguồn để tìm ví dụ code của thuật ngữ: NB37 ORIGINAL_CELLS[4–19]; source C68; NB12–15; NB19–28; NB30–44. Chỉ số thực tế, tham số và giới hạn của từng phương pháp được dẫn sát nội dung ở [mục4/6](02_models.md) và [timeline](03_timeline.md).
